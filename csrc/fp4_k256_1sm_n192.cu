#include "gemm_kernel.cuh"
using T = bme::Fp4K256Traits<false, 192>;
BME_KERNEL(fp4_k256_1sm_n192, T, false)
