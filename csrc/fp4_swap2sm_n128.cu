#include "gemm_kernel.cuh"
using T = bme::Fp4Traits<true, 128, true>;
BME_KERNEL(fp4_swap2sm_n128, T, true)
