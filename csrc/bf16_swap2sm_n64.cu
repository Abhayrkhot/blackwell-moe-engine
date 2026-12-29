#include "gemm_kernel.cuh"
using T = bme::Bf16Traits<true, 64, true>;
BME_KERNEL(bf16_swap2sm_n64, T, true)
