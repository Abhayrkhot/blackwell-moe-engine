"""Build and cache the image without a GPU (a few cents at most): modal run modal_runner/warm.py"""
import modal

image = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("numpy")
)
app = modal.App("bme-warm", image=image)


@app.function(timeout=120, cpu=1, memory=4096)
def check():
    import torch
    return str(torch.__version__), str(torch.version.cuda)


@app.local_entrypoint()
def main():
    print(check.remote())
