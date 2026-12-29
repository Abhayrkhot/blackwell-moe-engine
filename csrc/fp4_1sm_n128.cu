#include "gemm_kernel.cuh"
using T = bme::Fp4Traits<false, 128>;
BME_KERNEL(fp4_1sm_n128, T, false)
