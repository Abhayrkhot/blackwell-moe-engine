"""Run one bench stage on a B300 and keep every finished row.

    modal run modal_runner/app.py --stage smoke --timeout 240

Rows are appended to results/<stage>.jsonl on a Modal volume and committed as they finish, so a timeout,
preemption or budget stop loses at most the row in flight. Running the same stage again skips finished rows.
"""

import pathlib
import sys
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parent.parent
# In the container Modal imports this file as /root/app.py, so the runner's folder has a fixed path there.
sys.path.insert(0, str(ROOT / "modal_runner") if modal.is_local() else "/root/modal_runner")
import budget  # noqa: E402

DEB = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64"
SANITIZERS = ["cuda-sanitizer-13-1_13.1.118-1_amd64.deb"]
image = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("numpy", "pytest==9.0.2", "nvidia-cudnn-frontend==1.35.1")
    .apt_install("curl")
    .run_commands(*[f"curl -sSfo /tmp/s.deb {DEB}/{f} && dpkg -x /tmp/s.deb /tmp/s && mkdir -p /opt/sanitizer && "
                    f"mv $(find /tmp/s -maxdepth 4 -type d -name 'cuda-*') /opt/sanitizer/ && rm -rf /tmp/s*" for f in SANITIZERS])
    .add_local_dir(ROOT / "modal_runner", "/root/modal_runner", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "bmoe", "/root/work/bmoe", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "bench", "/root/work/bench", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "tests", "/root/work/tests", ignore=["**/__pycache__"])
)
vol = modal.Volume.from_name("bme-results", create_if_missing=True)
app = modal.App("blackwell-moe-engine", image=image)


@app.function(cpu=1, memory=4096, timeout=90, max_containers=1, retries=0)
def preflight(stage: str):
    """Same image and imports, no GPU. A container that cannot import would restart forever on a paid GPU."""
    import py_compile

    sys.path.insert(0, "/root/work")
    import bmoe

    py_compile.compile(f"/root/work/bench/{stage}.py", doraise=True)
    return bmoe.kernels()


@app.function(gpu="B300", cpu=budget.CORES, memory=budget.GIB * 1024, volumes={"/results": vol}, timeout=600,
              max_containers=1, retries=0, scaledown_window=2)
def run_stage(stage: str, args: list[str], deadline_s: int, name: str):
    import subprocess
    import threading

    t0 = time.time()
    vol.reload()
    p = subprocess.Popen(["python", "-m", f"bench.{stage}", "--out", f"/results/{name}.jsonl", "--deadline",
                          str(deadline_s), *args], cwd="/root/work", stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    stop = threading.Event()

    def commit():
        while not stop.wait(10):
            vol.commit()

    threading.Thread(target=commit, daemon=True).start()
    for line in p.stdout:
        print(line, end="", flush=True)
    code = p.wait()
    stop.set()
    vol.commit()
    f = pathlib.Path(f"/results/{name}.jsonl")
    return code, f.read_text() if f.exists() else "", time.time() - t0


@app.local_entrypoint()
def main(stage: str, timeout: int = 240, args: str = "", gpu: str = "B300"):
    name = stage if gpu == "B300" else f"{stage}_{gpu.lower().replace(':', 'x')}"  # each GPU setup has its own results
    call = preflight.spawn(stage)
    try:
        print("preflight ok:", call.get(timeout=240))
    except BaseException:
        call.cancel()
        raise
    d = budget.reserve(stage, timeout, gpu)
    # Queueing for a GPU is free, so cost uses the container's own clock. If the run dies before
    # reporting, the ledger keeps its worst case.
    try:
        # the bench stops itself 20 s before the hard kill, so the last commit always lands
        code, text, gpu_s = run_stage.with_options(timeout=timeout, gpu=gpu).remote(stage, args.split(), timeout - 20, name)
        if text:
            (ROOT / "results").mkdir(exist_ok=True)
            (ROOT / f"results/{name}.jsonl").write_text(text)
        print("exit code", code, "rows", text.count("\n"))
        budget.settle(d, gpu_s + budget.START_S, code == 0)
    except BaseException:
        print("run did not finish: recover its rows with  modal volume get bme-results", f"{name}.jsonl results/")
        raise
