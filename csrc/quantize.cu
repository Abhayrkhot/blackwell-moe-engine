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

// ---- Fused row kernels: one block per token row, each row with its own global scale ----
// The row's scale is undone by whichever kernel reads the GEMM output next, so no pass over the whole tensor is
// needed before quantizing.

constexpr int kRowThreads = 256;

__device__ float block_max(float m, float* sh) {
#pragma unroll
  for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
  __syncthreads();
  m = 0.f;
#pragma unroll
  for (int w = 0; w < kRowThreads / 32; ++w) m = fmaxf(m, sh[w]);
  return m;
}

// Quantize one row given get(col); returns its global scale.
template <class Get>
__device__ float quantize_row(Get get, int r, int K, int sf_row, uint8_t* q, uint8_t* sf, float* sh) {
  const int S = K / 16;
  float m = 0.f;
  for (int s = threadIdx.x; s < S; s += kRowThreads)
#pragma unroll
    for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(get(s * 16 + j)));
  m = block_max(m, sh);
  const float g = m > 0.f ? fminf(2688.f / m, 1e37f) : 1.f;  // 2688 = 6 * 448
  uint8_t* const tile = sf + long(sf_row >> 7) * (S / 4) * 512;
  const int t = sf_row & 127, in_tile = (t & 7) * 16 + ((t >> 3) & 3) * 128 + (t >> 5) * 4;
  uint64_t* const qr = reinterpret_cast<uint64_t*>(q) + long(r) * S;
  for (int s = threadIdx.x; s < S; s += kRowThreads) {
    float v[16], b = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      v[j] = get(s * 16 + j) * g;
      b = fmaxf(b, fabsf(v[j]));
    }
    const uint8_t c = enc_ue4m3(b / 6.f);
    const float d = dec_ue4m3(c);
    uint64_t w = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) w |= uint64_t(enc_e2m1(v[j] / d)) << (4 * j);
    qr[s] = w;
    tile[long(s >> 2) * 512 + in_tile + (s & 3)] = c;
  }
  return g;
}

__global__ void __launch_bounds__(kRowThreads)
    gather_quantize_kernel(const uint16_t* __restrict__ x, const int* __restrict__ xrow, int K,
                           const int* __restrict__ sf_row, uint8_t* q, uint8_t* sf, float* inv) {
  __shared__ float sh[kRowThreads / 32];
  const int r = blockIdx.x;
  const uint16_t* p = x + long(xrow[r]) * K;
  const float g = quantize_row([&](int c) { return load(p + c); }, r, K, sf_row[r], q, sf, sh);
  if (threadIdx.x == 0) inv[r] = 1.f / g;
}

__device__ float swiglu(const uint16_t* p, int c, int I, float s) {
  const float a = load(p + c) * s;
  return a / (1.f + expf(-a)) * (load(p + I + c) * s);
}

// gu [rows, 2I] still carries 1/inv_in[r]. Writes silu(gate) * up as NVFP4 and post[r] = w[r] / g.
__global__ void __launch_bounds__(kRowThreads)
    swiglu_quantize_kernel(const uint16_t* __restrict__ gu, const float* __restrict__ inv_in,
                           const float* __restrict__ w, int I, const int* __restrict__ sf_row, uint8_t* q, uint8_t* sf,
                           float* post) {
  __shared__ float sh[kRowThreads / 32];
  const int r = blockIdx.x;
  const uint16_t* p = gu + long(r) * 2 * I;
  const float s = inv_in[r];
  const float g = quantize_row([&](int c) { return swiglu(p, c, I, s); }, r, I, sf_row[r], q, sf, sh);
  if (threadIdx.x == 0) post[r] = w[r] / g;
}

__device__ uint16_t to_bf16(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// BF16 versions of the two kernels above, so the BF16 baseline gets the same fusion.
__global__ void gather_kernel(const uint16_t* __restrict__ x, const int* __restrict__ xrow, int K, uint16_t* out) {
  const uint64_t* p = reinterpret_cast<const uint64_t*>(x + long(xrow[blockIdx.x]) * K);
  uint64_t* o = reinterpret_cast<uint64_t*>(out + long(blockIdx.x) * K);
  for (int c = threadIdx.x; c < K / 4; c += blockDim.x) o[c] = p[c];
}
__global__ void swiglu_kernel(const uint16_t* __restrict__ gu, int I, uint16_t* out) {
  const uint16_t* p = gu + long(blockIdx.x) * 2 * I;
  uint16_t* o = out + long(blockIdx.x) * I;
  for (int c = threadIdx.x; c < I; c += blockDim.x) o[c] = to_bf16(swiglu(p, c, I, 1.f));
}

}  // namespace

void gather_quantize(const void* x, const int* xrow, int rows, int K, const int* sf_row, void* q, void* sf, float* inv,
                     cudaStream_t st) {
  gather_quantize_kernel<<<rows, kRowThreads, 0, st>>>((const uint16_t*)x, xrow, K, sf_row, (uint8_t*)q, (uint8_t*)sf,
                                                       inv);
}
void swiglu_quantize(const void* gu, const float* inv_in, const float* w, int rows, int I, const int* sf_row, void* q,
                     void* sf, float* post, cudaStream_t st) {
  swiglu_quantize_kernel<<<rows, kRowThreads, 0, st>>>((const uint16_t*)gu, inv_in, w, I, sf_row, (uint8_t*)q,
                                                       (uint8_t*)sf, post);
}
void gather_bf16(const void* x, const int* xrow, int rows, int K, void* out, cudaStream_t st) {
  gather_kernel<<<rows, 256, 0, st>>>((const uint16_t*)x, xrow, K, (uint16_t*)out);
}
void swiglu_bf16(const void* gu, int rows, int I, void* out, cudaStream_t st) {
  swiglu_kernel<<<rows, 256, 0, st>>>((const uint16_t*)gu, I, (uint16_t*)out);
}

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
