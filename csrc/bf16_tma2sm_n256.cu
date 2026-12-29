#include "gemm_kernel.cuh"
using T = bme::Bf16Traits<true, 256>;
BME_KERNEL(bf16_tma2sm_n256, T, true, true)
