#include "gemm_kernel.cuh"
using T = bme::Fp4Traits<true, 256, false, bme::Ahead::Burst>;
BME_KERNEL(fp4_burst2sm_n256, T, true)
