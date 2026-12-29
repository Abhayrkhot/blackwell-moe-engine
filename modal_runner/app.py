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
sys.path.insert(0, str(ROOT / "modal_runner"))
import budget  # noqa: E402

image = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("numpy")
    .add_local_dir(ROOT / "modal_runner", "/root/modal_runner", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "bmoe", "/root/work/bmoe", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "bench", "/root/work/bench", ignore=["**/__pycache__"])
)
vol = modal.Volume.from_name("bme-results", create_if_missing=True)
app = modal.App("blackwell-moe-engine", image=image)


@app.function(gpu="B300", cpu=budget.CORES, memory=budget.GIB * 1024, volumes={"/results": vol}, timeout=600,
              max_containers=1, retries=0, scaledown_window=2)
def run_stage(stage: str, args: list[str], deadline_s: int):
    import subprocess
    import threading

    vol.reload()
    p = subprocess.Popen(["python", "-m", f"bench.{stage}", "--out", f"/results/{stage}.jsonl", "--deadline",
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
    f = pathlib.Path(f"/results/{stage}.jsonl")
    return code, f.read_text() if f.exists() else ""


@app.local_entrypoint()
def main(stage: str, timeout: int = 240, args: str = ""):
    d = budget.reserve(stage, timeout)
    t, ok = time.time(), False
    try:
        # the bench stops itself 20 s before the hard kill, so the last commit always lands
        code, text = run_stage.with_options(timeout=timeout).remote(stage, args.split(), timeout - 20)
        ok = code == 0
        if text:
            (ROOT / "results").mkdir(exist_ok=True)
            (ROOT / f"results/{stage}.jsonl").write_text(text)
        print("exit code", code, "rows", text.count("\n"))
    finally:
        budget.settle(d, time.time() - t, ok)
