#include "gemm_kernel.cuh"
using T = bme::Fp4Traits<false, 256>;
BME_KERNEL(fp4_tma1sm_n256, T, false, true)
