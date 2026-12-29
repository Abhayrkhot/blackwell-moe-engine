"""Image build step: download only the TensorRT-LLM grouped-GEMM kernels for Blackwell, not every attention kernel."""
from flashinfer import artifacts

every = artifacts.get_subdir_file_list
blackwell = lambda n: n.startswith(artifacts.ArtifactPath.TRTLLM_GEN_BMM) and ("Sm100a" in n or "Sm103a" in n)  # noqa: E731
artifacts.get_subdir_file_list = lambda: [f for f in every() if f[0].endswith((".h", ".txt")) or blackwell(f[0])]
print(len(artifacts.get_subdir_file_list()), "files")
artifacts.download_artifacts()
