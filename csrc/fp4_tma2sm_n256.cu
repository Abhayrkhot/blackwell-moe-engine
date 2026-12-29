#include "gemm_kernel.cuh"
using T = bme::Fp4Traits<true, 256>;
BME_KERNEL(fp4_tma2sm_n256, T, true, true)
