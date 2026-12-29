#include "gemm_kernel.cuh"
using T = bme::Bf16Traits<false, 64, true>;
BME_KERNEL(bf16_swap1sm_n64, T, false)
