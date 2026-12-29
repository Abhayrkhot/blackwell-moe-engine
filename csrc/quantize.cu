// NVFP4 quantizer: E2M1 values, one unsigned E4M3 scale per 16 values, one global scale per tensor.
//   s_b = ue4m3(max|x_b| * g / 6),  q = e2m1(x * g / s_b),  x ~ q * s_b / g
#include <cuda_runtime.h>
#include <cstdint>
#include "quantize.h"

namespace bme {
namespace {

__device__ float load(const float* p) { return *p; }
__device__ float load(const uint16_t* p) {  // bf16
  return __uint_as_float(uint32_t(*p) << 16);
}

// Round to nearest even; clamped to [2^-9, 448] so a scale is never zero, inf or nan.
__device__ uint8_t enc_ue4m3(float v) {
  if (!(v > 0.001953125f)) return 1;
  if (v >= 448.f) return 0x7E;
  int e;
  frexpf(v, &e);
  e -= 1;                                   // v = 1.m * 2^e
  if (e < -6) return uint8_t(rintf(v * 512.f));  // subnormal; 8 rolls over into the first normal
  int m = int(rintf(ldexpf(v, 3 - e)));     // 8..16
  return uint8_t(((e + 7) << 3) + (m - 8)); // m == 16 carries into the exponent
}
__device__ float dec_ue4m3(uint8_t c) {
  int e = c >> 3, m = c & 7;
  return e ? ldexpf(8.f + m, e - 10) : m * 0.001953125f;
}
__device__ uint32_t enc_e2m1(float v) {
  float a = fabsf(v);
  uint32_t c;
  if (a <= 2.f) c = uint32_t(rintf(a * 2.f));             // 0, .5, 1, 1.5, 2
  else if (a <= 4.f) c = 2u + uint32_t(rintf(a));         // 2, 3, 4 -> 4, 5, 6
  else c = a <= 5.f ? 6u : 7u;                            // 4, 6 (ties to even, saturates; nan -> 7)
  return c | (signbit(v) ? 8u : 0u);
}

// One thread per block of 16 values.
template <class T>
__global__ void quantize_kernel(const T* x, const int* xrow, long rows, int K, const int* sf_row, const float* gscale,
                                const int* gidx, uint8_t* q, uint8_t* sf) {
  const int S = K / 16;
  const long i = long(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * S) return;
  const long r = i / S;
  const int s = int(i % S);
  const float g = gscale[gidx ? gidx[r] : 0];
  const T* p = x + (xrow ? long(xrow[r]) : r) * K + s * 16;  // optional gather, so routing needs no copy
  float v[16], m = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    v[j] = load(p + j) * g;
    m = fmaxf(m, fabsf(v[j]));
  }
  const uint8_t c = enc_ue4m3(m / 6.f);
  const float d = dec_ue4m3(c);
  uint64_t w = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) w |= uint64_t(enc_e2m1(v[j] / d)) << (4 * j);
  reinterpret_cast<uint64_t*>(q)[i] = w;
  // SM103 scale layout (differs from SM100): 512-byte tiles of 128 rows x 4 scales; K tiles are contiguous within 128 padded rows.
  const long pr = sf_row[r];
  const int t = int(pr & 127);
  sf[(pr >> 7) * (S / 4) * 512 + long(s >> 2) * 512 + (t & 7) * 16 + ((t >> 3) & 3) * 128 + (t >> 5) * 4 + (s & 3)] = c;
}

}  // namespace

void quantize(const void* x, const int* xrow, bool bf16, long rows, int K, const int* sf_row, const float* gscale, const int* gidx,
              void* q, void* sf, cudaStream_t st) {
  if (rows == 0) return;
  const unsigned blocks = unsigned((rows * (K / 16) + 255) / 256);
  if (bf16)
    quantize_kernel<uint16_t><<<blocks, 256, 0, st>>>((const uint16_t*)x, xrow, rows, K, sf_row, gscale, gidx, (uint8_t*)q,
                                                      (uint8_t*)sf);
  else
    quantize_kernel<float><<<blocks, 256, 0, st>>>((const float*)x, xrow, rows, K, sf_row, gscale, gidx, (uint8_t*)q,
                                                   (uint8_t*)sf);
}

}  // namespace bme
