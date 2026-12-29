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
    .pip_install("numpy", "pytest==9.0.2", "nvidia-cudnn-frontend==1.35.1", "safetensors", "tokenizers==0.22.2", "pyarrow")
    .apt_install("curl")
    .run_commands(*[f"curl -sSfo /tmp/s.deb {DEB}/{f} && dpkg -x /tmp/s.deb /tmp/s && mkdir -p /opt/sanitizer && "
                    f"mv $(find /tmp/s -maxdepth 4 -type d -name 'cuda-*') /opt/sanitizer/ && rm -rf /tmp/s*" for f in SANITIZERS])
    .add_local_dir(ROOT / "modal_runner", "/root/modal_runner", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "build/lite", "/root/lite")  # the build without Blackwell kernels, from scripts/test_box.sh
    .add_local_dir(ROOT / "bmoe", "/root/work/bmoe", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "bench", "/root/work/bench", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "tests", "/root/work/tests", ignore=["**/__pycache__"])
)
FI = "0.7.8"
base = modal.Image.from_registry("python:3.12-slim-trixie")
# FlashInfer brings its kernels as a prebuilt wheel plus NVIDIA's TensorRT-LLM kernels, downloaded once here.
big = (
    base.pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("numpy", "nvidia-cudnn-frontend==1.35.1", f"flashinfer-python=={FI}")
    .pip_install(f"flashinfer-jit-cache=={FI}+cu130", extra_index_url="https://flashinfer.ai/whl/cu130")
    .env({"FLASHINFER_CUBIN_DOWNLOAD_THREADS": "24", "FLASHINFER_LOGGING_LEVEL": "WARNING"})
    .add_local_file(ROOT / "modal_runner/fetch_kernels.py", "/root/fetch_kernels.py", copy=True)
    .run_commands("python /root/fetch_kernels.py")
)
serve = (
    base.pip_install("vllm==0.36.0", "pyarrow", "tokenizers")
    .pip_install("flashinfer-jit-cache==0.7.6.post1+cu130", extra_index_url="https://flashinfer.ai/whl/cu130")
    .env({"FLASHINFER_CUBIN_DOWNLOAD_THREADS": "24", "FLASHINFER_LOGGING_LEVEL": "WARNING", "VLLM_HAS_FLASHINFER_CUBIN": "1"})
    .add_local_file(ROOT / "modal_runner/fetch_kernels.py", "/root/fetch_kernels.py", copy=True)
    .run_commands("python /root/fetch_kernels.py")
    .apt_install("gcc", "libc6-dev")  # Triton compiles vLLM's helper kernels at start-up
    # what `pip install` of this repo registers, without compiling it again
    .run_commands("d=$(python -c 'import site; print(site.getsitepackages()[0])') && mkdir -p $d/bmoe-0.1.dist-info && "
                  "printf 'Metadata-Version: 2.1\\nName: bmoe\\nVersion: 0.1\\n' > $d/bmoe-0.1.dist-info/METADATA && "
                  "printf '[vllm.general_plugins]\\nbmoe = bmoe.vllm_plugin:register\\n' > $d/bmoe-0.1.dist-info/entry_points.txt && "
                  "echo /root/work > $d/bmoe.pth")
)
for d in ("modal_runner", "bmoe", "bench"):
    serve = serve.add_local_dir(ROOT / d, "/root/modal_runner" if d == "modal_runner" else f"/root/work/{d}", ignore=["**/__pycache__"])
for d in ("modal_runner", "bmoe", "bench", "tests"):
    big = big.add_local_dir(ROOT / d, "/root/modal_runner" if d == "modal_runner" else f"/root/work/{d}", ignore=["**/__pycache__"])
models = modal.Volume.from_name("bme-models", create_if_missing=True)
vol = modal.Volume.from_name("bme-results", create_if_missing=True)
app = modal.App("blackwell-moe-engine", image=image)


@app.function(cpu=1, memory=4096, timeout=90, max_containers=1, retries=0)
def preflight(stage: str):
    """Same image and imports, no GPU. A container that cannot import would restart forever on a paid GPU."""
    import py_compile

    sys.path.insert(0, "/root/work")
    import bmoe

    py_compile.compile(f"/root/work/bench/{stage}.py", doraise=True)
    if stage == "vs_flashinfer":
        import flashinfer  # noqa: F401
    if stage == "model":
        import pyarrow, safetensors, tokenizers  # noqa: E401, F401
    return bmoe.kernels()


@app.function(image=big, cpu=1, memory=8192, timeout=120, max_containers=1, retries=0)
def preflight_big(stage: str):
    return preflight.local(stage)


@app.function(gpu="B300", cpu=budget.CORES, memory=budget.GIB * 1024, volumes={"/results": vol, "/models": models}, timeout=600,
              max_containers=1, retries=0, scaledown_window=2)
def run_stage(stage: str, args: list[str], deadline_s: int, name: str):
    return work(stage, args, deadline_s, name)


@app.function(image=big, gpu="B300", cpu=budget.CORES, memory=budget.GIB * 1024, volumes={"/results": vol},
              timeout=600, max_containers=1, retries=0, scaledown_window=2)
def run_big(stage: str, args: list[str], deadline_s: int, name: str):
    return work(stage, args, deadline_s, name)


@app.function(image=serve, cpu=2, memory=16384, timeout=180, max_containers=1, retries=0)
def preflight_serve(stage: str):
    """The plugin must load, and find everything it patches, before a GPU is paid for."""
    import os
    os.environ["BMOE_VLLM"] = "1"
    import vllm.model_executor.layers.quantization.modelopt as mo
    from vllm.plugins import load_general_plugins

    from vllm.utils.flashinfer import has_flashinfer

    assert has_flashinfer(), "vLLM would fall back to slower kernels, an unfair baseline"
    load_general_plugins()
    assert mo.select_nvfp4_moe_backend.__module__ == "bmoe.vllm_plugin", "the plugin did not load"
    return preflight.local(stage)


@app.function(image=serve, gpu="B300", cpu=budget.CORES, memory=budget.GIB * 1024, volumes={"/results": vol, "/models": models},
              timeout=600, max_containers=1, retries=0, scaledown_window=2)
def run_serve(stage: str, args: list[str], deadline_s: int, name: str):
    return work(stage, args, deadline_s, name)


def work(stage: str, args: list[str], deadline_s: int, name: str):
    import subprocess
    import threading

    t0 = time.time()
    vol.reload()
    if "A10" in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout:  # cheap GPUs, for logic only
        subprocess.run("cp /root/lite/_C*.so /root/work/bmoe/", shell=True, check=True)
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
def main(stage: str, timeout: int = 240, args: str = "", gpu: str = "B300", check_only: bool = False):
    name = stage if gpu == "B300" else f"{stage}_{gpu.lower().replace(':', 'x')}"  # each GPU setup has its own results
    check, run = {"vs_flashinfer": (preflight_big, run_big), "vllm_serve": (preflight_serve, run_serve)}.get(stage, (preflight, run_stage))
    call = check.spawn(stage)
    try:
        print("preflight ok:", call.get(timeout=1200))
    except BaseException:
        call.cancel()
        raise
    if check_only:
        return
    d = budget.reserve(stage, timeout, gpu)
    # Queueing for a GPU is free, so cost uses the container's own clock. If the run dies before
    # reporting, the ledger keeps its worst case.
    try:
        # the bench stops itself 20 s before the hard kill, so the last commit always lands
        code, text, gpu_s = run.with_options(timeout=timeout, gpu=gpu).remote(
            stage, args.split(), timeout - 20, name)
        if text:
            (ROOT / "results").mkdir(exist_ok=True)
            (ROOT / f"results/{name}.jsonl").write_text(text)
        print("exit code", code, "rows", text.count("\n"))
        budget.settle(d, gpu_s + budget.START_S, code == 0)
    except BaseException:
        print("run did not finish: recover its rows with  modal volume get bme-results", f"{name}.jsonl results/")
        raise
