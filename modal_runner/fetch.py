"""Put the pretrained model and the evaluation sets on a Modal volume, using a CPU container: modal run modal_runner/fetch.py"""
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]")
vol = modal.Volume.from_name("bme-models", create_if_missing=True)
app = modal.App("bme-fetch", image=image)


@app.function(volumes={"/models": vol}, cpu=4, memory=16384, timeout=1500, retries=0)
def fetch():
    import pathlib
    import time

    from huggingface_hub import snapshot_download

    t = time.time()
    snapshot_download("Qwen/Qwen3-30B-A3B", revision="ad44e777bcd18fa416d9da3bd8f70d33ebb85d39", local_dir="/models/qwen3")
    # the same model as NVFP4, calibrated by NVIDIA with ModelOpt
    snapshot_download("nvidia/Qwen3-30B-A3B-NVFP4", revision="2538ded2a4edb247b4d2b4a8ba24e44bd4c017c3", local_dir="/models/qwen3-nvfp4")
    snapshot_download("Salesforce/wikitext", repo_type="dataset", allow_patterns="wikitext-2-raw-v1/test*", local_dir="/models/wikitext")
    snapshot_download("cais/mmlu", repo_type="dataset", allow_patterns="all/test*", local_dir="/models/mmlu")
    vol.commit()
    files = [f for f in pathlib.Path("/models").rglob("*") if f.is_file() and ".cache" not in f.parts]
    return round(time.time() - t), sum(f.stat().st_size for f in files) / 1e9, [str(f) for f in files if f.suffix != ".safetensors"]


@app.local_entrypoint()
def main():
    print(fetch.remote())
