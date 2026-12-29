// NVFP4 quantizer: E2M1 values, one unsigned E4M3 scale per 16 values, one global scale per tensor.
//   s_b = ue4m3(max|x_b| * g / 6),  q = e2m1(x * g / s_b),  x ~ q * s_b / g
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include "cutlass/arch/grid_dependency_control.h"
#include "pdl.h"
#include "quantize.h"

namespace bme {
namespace {

__device__ float load(const float* p) { return *p; }
__device__ float load(const uint16_t* p) {  // bf16
  return __uint_as_float(uint32_t(*p) << 16);
}

// Adding 2^23 leaves an integer, rounded to nearest even, in the low mantissa bits. Cheaper than float-to-int.
constexpr float kInt = 8388608.f;

// Round to nearest even; clamped to [2^-9, 448] so a scale is never zero, inf or nan.
__device__ uint32_t enc_ue4m3(float v) {
  if (!(v > 0.001953125f)) return 1;
  if (v >= 448.f) return 0x7E;
  if (v < 0.015625f) return __float_as_uint(fmaf(v, 512.f, kInt)) & 15;  // subnormal; 8 is the first normal
  const uint32_t u = __float_as_uint(v);
  return ((u + 0x7ffffu + ((u >> 20) & 1u)) >> 20) - (120u << 3);  // keep 3 mantissa bits, rebias 127 to 7
}
__device__ float dec_ue4m3(uint32_t c) {
  return c >= 8 ? __uint_as_float((c << 20) + (120u << 23)) : c * 0.001953125f;
}
// Codes 0..7 are 0, .5, 1, 1.5, 2, 3, 4, 6: steps of .5 up to 2, of 1 up to 4, then of 2. Saturates; nan -> 7.
__device__ uint32_t enc_e2m1(float v) {
  const float a = fminf(fabsf(v), 6.f);
  const float mul = a <= 2.f ? 2.f : a <= 4.f ? 1.f : .5f, off = a <= 2.f ? kInt : a <= 4.f ? kInt + 2.f : kInt + 4.f;
  return (__float_as_uint(fmaf(a, mul, off)) & 7u) | ((__float_as_uint(v) >> 28) & 8u);
}
// 16 scaled values -> 16 codes and their scale code.
__device__ uint2 encode16(const float* v, uint32_t& scale) {
  float m = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
  scale = enc_ue4m3(m / 6.f);
  const float d = 1.f / dec_ue4m3(scale);
  uint2 w = {0, 0};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    w.x |= enc_e2m1(v[j] * d) << (4 * j);
    w.y |= enc_e2m1(v[j + 8] * d) << (4 * j);
  }
  return w;
}

// Scales live in tiles of 128 padded rows x 4 scales, 512 bytes each; the K tiles of 128 rows are contiguous. Offset of
// row t's scales in a tile. CUTLASS writes this layout differently for SM100 and SM103, but the offsets are the same.
__device__ __forceinline__ int tile_row(int t) { return (t & 31) * 16 + (t >> 5) * 4; }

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
  float v[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = load(p + j) * g;
  uint32_t c;
  reinterpret_cast<uint2*>(q)[i] = encode16(v, c);
  const long pr = sf_row[r];
  sf[(pr >> 7) * (S / 4) * 512 + long(s >> 2) * 512 + tile_row(int(pr & 127)) + (s & 3)] = uint8_t(c);
}

// ---- Fused row kernels: one block per token row, each row with its own global scale ----
// The row's scale is undone by whichever kernel reads the GEMM output next, so no pass over the whole tensor is
// needed before quantizing.

// One thread per 16 values and no idle threads: with too few busy threads the SM waits on memory instead of working.
constexpr int kRowThreads = 256;
int row_threads(int n) { return n >= kRowThreads ? kRowThreads : (n + 31) / 32 * 32; }

__device__ float block_max(float m, float* sh) {
#pragma unroll
  for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
  __syncthreads();
  m = 0.f;
  for (int w = 0; w < blockDim.x / 32; ++w) m = fmaxf(m, sh[w]);
  return m;
}

// 16 bf16 values (16-byte aligned) -> float, in two loads.
__device__ void load16(const uint16_t* p, float* v) {
  const uint4* q = reinterpret_cast<const uint4*>(p);
  const uint4 a = q[0], b = q[1];
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[2 * j] = __uint_as_float(w[j] << 16);
    v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
  }
}
__device__ float swiglu(float gate, float up) { return __fdividef(gate, 1.f + __expf(-gate)) * up; }

// Where row r's scale s lives, given the padded row that holds r's scales.
struct ScaleRow {
  uint8_t* p;
  __device__ ScaleRow(uint8_t* sf, int pr, int S) {
    p = sf + long(pr >> 7) * (S / 4) * 512 + tile_row(pr & 127);
  }
  __device__ uint8_t& operator[](int s) const { return p[long(s >> 2) * 512 + (s & 3)]; }
};

// Quantize one row given get(s, v), which computes values 16 s .. 16 s + 15, and put(s, codes, scale), which stores
// them; returns the row's global scale.
// Rows of up to 256 blocks are computed once and kept in registers; longer rows are computed again for the encoding.
template <class Get, class Put>
__device__ float quantize_row(Get get, Put put, int K, float* sh) {
  const int S = K / 16, first = threadIdx.x;
  float v[16] = {}, m = 0.f;
  for (int s = first + (S - 1 - first) / int(blockDim.x) * int(blockDim.x); s >= first && first < S; s -= blockDim.x) {
    get(s, v);
#pragma unroll
    for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
  }
  m = block_max(m, sh);
  const float g = m > 0.f ? fminf(2688.f / m, 1e37f) : 1.f;  // 2688 = 6 * 448
  for (int s = first; s < S; s += blockDim.x) {
    if (s != first) get(s, v);
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= g;
    uint32_t c;
    const uint2 w = encode16(v, c);
    put(s, w, uint8_t(c));
  }
  return g;
}

// One block per token. The token's topk copies are identical, so quantize once and store at every inverse[t, k].
__global__ void __launch_bounds__(kRowThreads)
    gather_quantize_kernel(const uint16_t* __restrict__ x, const int* __restrict__ inverse, int topk, int K,
                           const int* __restrict__ sf_row, uint8_t* __restrict__ q, uint8_t* __restrict__ sf,
                           float* __restrict__ inv, const int* limit) {
  const int n = limit ? *limit : INT_MAX;  // sorted rows from here on belong to experts of other GPUs
  __shared__ float sh[kRowThreads / 32];
  const int t = blockIdx.x, S = K / 16;
  const uint16_t* p = x + long(t) * K;
  const int* to = inverse + long(t) * topk;
  auto put = [&](int s, uint2 w, uint8_t c) {
    for (int k = 0; k < topk; ++k) {
      const int r = to[k];
      if (r >= n) continue;
      reinterpret_cast<uint2*>(q)[long(r) * S + s] = w;
      ScaleRow(sf, sf_row[r], S)[s] = c;
    }
  };
  const float g = quantize_row([&](int s, float* v) { load16(p + 16 * s, v); }, put, K, sh);
  for (int k = threadIdx.x; k < topk; k += blockDim.x) inv[to[k]] = 1.f / g;
}

// gu [rows, 2I] still carries 1/inv_in[r]. Writes silu(gate) * up as NVFP4 and post[r] = w[r] / g.
__global__ void __launch_bounds__(kRowThreads)
    swiglu_quantize_kernel(const uint16_t* __restrict__ gu, const float* __restrict__ inv_in,
                           const float* __restrict__ w, int I, const int* __restrict__ sf_row,
                           uint8_t* __restrict__ q, uint8_t* __restrict__ sf, float* __restrict__ post, const int* limit) {
  cutlass::arch::wait_on_dependent_grids();    // the previous kernel's output, when launched with overlap
  cutlass::arch::launch_dependent_grids();     // the next GEMM may start its setup
  __shared__ float sh[kRowThreads / 32];
  const int r = blockIdx.x;
  if (limit && r >= *limit) return;
  const uint16_t* p = gu + long(r) * 2 * I;
  const float k = inv_in[r];
  auto get = [&](int s, float* v) {
    float u[16];
    load16(p + 16 * s, v);
    load16(p + I + 16 * s, u);
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = swiglu(v[j] * k, u[j] * k);
  };
  uint2* const qr = reinterpret_cast<uint2*>(q) + long(r) * (I / 16);
  const ScaleRow sr(sf, sf_row[r], I / 16);
  const float g = quantize_row(get, [&](int s, uint2 w, uint8_t c) { qr[s] = w, sr[s] = c; }, I, sh);
  if (threadIdx.x == 0) post[r] = w[r] / g;
}

__device__ uint32_t to_bf16(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

// BF16 versions of the two kernels above, so the BF16 baseline gets the same fusion and the same tuning.
__global__ void gather_kernel(const uint16_t* __restrict__ x, const int* __restrict__ inverse, int topk, int K,
                              uint16_t* __restrict__ out, const int* limit) {
  const long t = blockIdx.x, n = K / 8;
  const int end = limit ? *limit : INT_MAX;
  for (int c = threadIdx.x; c < n; c += blockDim.x) {
    const uint4 v = reinterpret_cast<const uint4*>(x)[t * n + c];
    for (int k = 0; k < topk; ++k)
      if (const int r = inverse[t * topk + k]; r < end) reinterpret_cast<uint4*>(out)[r * n + c] = v;
  }
}
__global__ void swiglu_kernel(const uint16_t* __restrict__ gu, int I, uint16_t* __restrict__ out, const int* limit) {
  cutlass::arch::wait_on_dependent_grids();    // the previous kernel's output, when launched with overlap
  cutlass::arch::launch_dependent_grids();     // the next GEMM may start its setup
  if (limit && int(blockIdx.x) >= *limit) return;
  const uint16_t* p = gu + long(blockIdx.x) * 2 * I;
  uint4* o = reinterpret_cast<uint4*>(out + long(blockIdx.x) * I);
  for (int s = threadIdx.x; s < I / 16; s += blockDim.x) {
    float v[16], u[16];
    load16(p + 16 * s, v);
    load16(p + I + 16 * s, u);
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      w[j] = to_bf16(swiglu(v[2 * j], u[2 * j])) | to_bf16(swiglu(v[2 * j + 1], u[2 * j + 1])) << 16;
    o[2 * s] = make_uint4(w[0], w[1], w[2], w[3]);
    o[2 * s + 1] = make_uint4(w[4], w[5], w[6], w[7]);
  }
}

}  // namespace

void gather_quantize(const void* x, const int* inverse, int T, int topk, int K, const int* sf_row, void* q, void* sf,
                     float* inv, const int* limit, cudaStream_t st) {
  gather_quantize_kernel<<<T, row_threads(K / 16), 0, st>>>((const uint16_t*)x, inverse, topk, K, sf_row, (uint8_t*)q,
                                                            (uint8_t*)sf, inv, limit);
}
void swiglu_quantize(const void* gu, const float* inv_in, const float* w, int rows, int I, const int* sf_row, void* q,
                     void* sf, float* post, const int* limit, bool pdl, cudaStream_t st) {
  launch(swiglu_quantize_kernel, rows, row_threads(I / 16), st, pdl, (const uint16_t*)gu, inv_in, w, I, sf_row, (uint8_t*)q,
         (uint8_t*)sf, post, limit);
}
void gather_bf16(const void* x, const int* inverse, int T, int topk, int K, void* out, const int* limit, cudaStream_t st) {
  gather_kernel<<<T, row_threads(K / 8), 0, st>>>((const uint16_t*)x, inverse, topk, K, (uint16_t*)out, limit);
}
void swiglu_bf16(const void* gu, int rows, int I, void* out, const int* limit, bool pdl, cudaStream_t st) {
  launch(swiglu_kernel, rows, row_threads(I / 16), st, pdl, (const uint16_t*)gu, I, (uint16_t*)out, limit);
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
