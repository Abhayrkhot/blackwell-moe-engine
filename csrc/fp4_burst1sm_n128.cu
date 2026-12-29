#include "gemm_kernel.cuh"
using T = bme::Fp4Traits<false, 128, false, bme::Ahead::Burst>;
BME_KERNEL(fp4_burst1sm_n128, T, false)
