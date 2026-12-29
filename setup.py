import glob
import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Blackwell kernels exist only for compute_103a (B300) and compute_100a (B200); a BME_LITE build is for the local dev GPU (sm_86).
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.6"
here = os.path.dirname(os.path.abspath(__file__))
# BME_LITE=1 leaves out the Blackwell kernels, so the quantizer can be tested on an older GPU.
LITE = os.environ.get("BME_LITE") == "1"
SRC = [f for f in sorted(glob.glob("csrc/*.cu")) if not (LITE and "sm_n" in f)]
NVCC = ["-O3", "-std=c++20", "--expt-relaxed-constexpr", "--expt-extended-lambda",
        "-DCUTLASS_ENABLE_GDC_FOR_SM100=1"]
if not LITE:
    NVCC += ["-gencode=arch=compute_103a,code=sm_103a", "-gencode=arch=compute_100a,code=sm_100a"]
setup(
    name="bmoe",
    packages=["bmoe"],
    entry_points={"vllm.general_plugins": ["bmoe = bmoe.vllm_plugin:register"]},
    ext_modules=[CUDAExtension(
        "bmoe._C",
        SRC + ["csrc/ext.cpp"],
        include_dirs=[os.path.join(here, "third_party/cutlass", d) for d in ("include", "tools/util/include")],
        extra_compile_args={"cxx": ["-O3", "-std=c++20"], "nvcc": NVCC},
    )],
    cmdclass={"build_ext": BuildExtension},
)
