#include "gemm_kernel.cuh"
using T = bme::Fp4Traits<false, 256, false, bme::Ahead::Rolling>;
BME_KERNEL(fp4_roll1sm_n256, T, false)
