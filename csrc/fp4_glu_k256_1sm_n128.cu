#include "gemm_kernel.cuh"
using T = bme::Fp4K256Traits<false, 128>;
BME_KERNEL(fp4_glu_k256_1sm_n128, T, false, false, bme::Out::Glu)
