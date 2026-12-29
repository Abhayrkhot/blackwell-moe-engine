#include "gemm_kernel.cuh"
using T = bme::Fp4K256Traits<true, 256>;
BME_KERNEL(fp4_glu_k256_2sm_n256, T, true, false, bme::Out::Glu)
