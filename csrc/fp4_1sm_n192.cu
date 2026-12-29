#include "gemm_kernel.cuh"
using T = bme::Fp4Traits<false, 192>;
BME_KERNEL(fp4_1sm_n192, T, false)
