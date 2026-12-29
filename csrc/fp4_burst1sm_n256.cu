#include "gemm_kernel.cuh"
using T = bme::Fp4Traits<false, 256, false, bme::Ahead::Burst>;
BME_KERNEL(fp4_burst1sm_n256, T, false)
