#include "gemm_kernel.cuh"
using T = bme::Bf16Traits<false, 128>;
BME_KERNEL(bf16_tma1sm_n128, T, false, true)
