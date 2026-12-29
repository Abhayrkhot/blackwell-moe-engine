#include "gemm_kernel.cuh"
using T = bme::Fp4Traits<false, 256>;
BME_KERNEL(fp4_sum_1sm_n256, T, false, false, bme::Out::Sum)
