#include "gemm_kernel.cuh"
using T = bme::Bf16Traits<false, 256>;
BME_KERNEL(bf16_1sm_n256, T, false)
