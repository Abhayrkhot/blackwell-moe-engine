// Routing kernels, ported from moe-grouped-gemm.
//   route   : stable counting sort of the T*topk (token, k) pairs by expert. No host synchronization.
//   scatter : sorted expert outputs * routing weight -> (token, k) order.
//   combine : y[t] = sum_k out[t*topk + k], FP32 accumulation, one rounding.
#include <cuda_runtime.h>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cub/block/block_scan.cuh>
#include "cutlass/arch/grid_dependency_control.h"
#include "pdl.h"
#include "quantize.h"
#include "routing.h"

namespace bme {
namespace {

__device__ __forceinline__ float from_bf16(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }
__device__ __forceinline__ uint16_t to_bf16(float f) {  // round to nearest even
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__global__ void __launch_bounds__(kThreads)
    hist_kernel(const int* __restrict__ ids, int n, int chunk, int E, int base_id, int* __restrict__ hist) {
  cutlass::arch::launch_dependent_grids();
  cutlass::arch::wait_on_dependent_grids();
  extern __shared__ int sh[];
  for (int e = threadIdx.x; e < E; e += kThreads) sh[e] = 0;
  __syncthreads();
  const int base = blockIdx.x * chunk;
  for (int i = base + threadIdx.x; i < min(base + chunk, n); i += kThreads) atomicAdd(&sh[clamp_id(ids[i], E, base_id)], 1);
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += kThreads) hist[blockIdx.x * E + e] = sh[e];
}

// Thread e owns expert e: offsets = exclusive scan of per-expert totals, and hist[b][e] is
// rewritten in place as the first output position of block b's pairs for expert e.
__global__ void __launch_bounds__(kMaxExperts)
    scan_kernel(int* __restrict__ hist, int nblocks, int E, int* __restrict__ offsets,
                int* __restrict__ pad) {
  cutlass::arch::launch_dependent_grids();
  cutlass::arch::wait_on_dependent_grids();
  using Scan = cub::BlockScan<int, kMaxExperts>;
  __shared__ typename Scan::TempStorage tmp;
  const int e = threadIdx.x;
  int total = 0;
  if (e < E)
    for (int b = 0; b < nblocks; ++b) total += hist[b * E + e];
  int first, all;
  Scan(tmp).ExclusiveSum(total, first, all);
  if (e < E) {
    offsets[e] = first;
    int run = first;
    for (int b = 0; b < nblocks; ++b) {
      const int c = hist[b * E + e];
      hist[b * E + e] = run;
      run += c;
    }
  }
  if (e == 0) offsets[E] = all;
  if (pad) {  // every expert padded to 128 rows, as the NVFP4 scale layout needs
    int pf, pall;
    __syncthreads();
    Scan(tmp).ExclusiveSum((total + 127) & ~127, pf, pall);
    if (e < E) pad[e] = pf;
    if (e == 0) pad[E] = pall;
  }
}

// Each block places its chunk in input order, kThreads pairs per round. Within a round, pairs of the
// same expert are ranked by (warp, lane): __match_any_sync ranks them inside a warp and a small
// per-(warp, expert) count table gives the offset across warps. run[e] carries the count between rounds.
__global__ void __launch_bounds__(kThreads)
    scatter_kernel(const int* __restrict__ ids, const float* __restrict__ weights, int n, int chunk, int E, int base_id, int topk,
                   const int* __restrict__ start, int* __restrict__ order, int* __restrict__ a_rows,
                   float* __restrict__ sorted_w, const int* __restrict__ off,
                   const int* __restrict__ pad, int* __restrict__ sf_row, int* __restrict__ inverse) {
  cutlass::arch::launch_dependent_grids();
  cutlass::arch::wait_on_dependent_grids();
  extern __shared__ int sh[];
  int* cnt = sh;                    // [kWarps][E + 1]; column E is the out-of-range sentinel
  int* run = sh + kWarps * (E + 1);  // [E]
  for (int i = threadIdx.x; i < kWarps * (E + 1); i += kThreads) cnt[i] = 0;
  for (int e = threadIdx.x; e < E; e += kThreads) run[e] = start[blockIdx.x * E + e];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int base = blockIdx.x * chunk;
  const int end = min(base + chunk, n);
  for (int r0 = base; r0 < end; r0 += kThreads) {
    const int i = r0 + threadIdx.x;
    const bool valid = i < end;
    const int e = valid ? clamp_id(ids[i], E, base_id) : E;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    const int rank = __popc(peers & ((1u << lane) - 1u));
    const int c = __popc(peers);
    if (rank == 0) cnt[warp * (E + 1) + e] = c;
    __syncthreads();
    int before = 0, after = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const int v = cnt[w * (E + 1) + e];
      before += w < warp ? v : 0;
      after += w > warp ? v : 0;
    }
    const int pos = valid ? run[e] + before + rank : 0;
    __syncthreads();  // everyone has read run[] and cnt[] for this round
    if (rank == 0 && e < E) {
      if (after == 0) run[e] += before + c;  // last warp holding e advances the running count
      cnt[warp * (E + 1) + e] = 0;
    }
    if (valid) {
      order[pos] = i;
      a_rows[pos] = i / topk;
      if (weights) sorted_w[pos] = weights[i];
      if (pad) sf_row[pos] = pad[e] + pos - off[e];
      if (inverse) inverse[i] = pos;
    }
    __syncthreads();  // run[] / cnt[] updates visible before the next round
  }
}

// All three passes in one block, for small batches: three launches cost more than the work.
constexpr int kOneT = kMaxExperts, kOneW = kOneT / 32;
__global__ void __launch_bounds__(kOneT)
    route_one_kernel(const int* __restrict__ ids, const float* __restrict__ weights, int n, int E, int base_id, int topk,
                     int* __restrict__ off, int* __restrict__ order, int* __restrict__ a_rows, float* __restrict__ sorted_w,
                     int* __restrict__ pad, int* __restrict__ sf_row, int* __restrict__ inverse) {
  cutlass::arch::launch_dependent_grids();
  cutlass::arch::wait_on_dependent_grids();
  using Scan = cub::BlockScan<int, kOneT>;
  extern __shared__ int sh[];
  __shared__ typename Scan::TempStorage tmp;
  int *cnt = sh, *run = sh + kOneW * (E + 1), *shift = run + E;  // shift[e] = padded start minus start
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < kOneW * (E + 1) + E; i += kOneT) sh[i] = 0;
  __syncthreads();
  for (int i = tid; i < n; i += kOneT) atomicAdd(&run[clamp_id(ids[i], E, base_id)], 1);
  __syncthreads();
  const int total = tid < E ? run[tid] : 0;
  int first, all, pf, pall;
  Scan(tmp).ExclusiveSum(total, first, all);
  __syncthreads();
  Scan(tmp).ExclusiveSum((total + 127) & ~127, pf, pall);
  if (tid < E) off[tid] = first, pad[tid] = pf, run[tid] = first, shift[tid] = pf - first;
  if (tid == 0) off[E] = all, pad[E] = pall;
  __syncthreads();
  for (int r0 = 0; r0 < n; r0 += kOneT) {  // the same ranking as scatter_kernel
    const int i = r0 + tid;
    const bool valid = i < n;
    const int e = valid ? clamp_id(ids[i], E, base_id) : E;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    const int rank = __popc(peers & ((1u << lane) - 1u)), c = __popc(peers);
    if (rank == 0) cnt[warp * (E + 1) + e] = c;
    __syncthreads();
    int before = 0, after = 0;
#pragma unroll
    for (int w = 0; w < kOneW; ++w) {
      const int v = cnt[w * (E + 1) + e];
      before += w < warp ? v : 0;
      after += w > warp ? v : 0;
    }
    const int pos = valid ? run[e] + before + rank : 0;
    __syncthreads();
    if (rank == 0 && e < E) {
      if (after == 0) run[e] += before + c;
      cnt[warp * (E + 1) + e] = 0;
    }
    if (valid) {
      order[pos] = i, a_rows[pos] = i / topk, sorted_w[pos] = weights[i];
      sf_row[pos] = pos + shift[e], inverse[i] = pos;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(128) combine_kernel(const uint16_t* __restrict__ out, uint16_t* __restrict__ y, int topk, int H) {
  const int t = blockIdx.x;
  for (int c = threadIdx.x * 8; c < H; c += blockDim.x * 8) {
    float acc[8] = {};
    for (int k = 0; k < topk; ++k) {
      const int4 v = *reinterpret_cast<const int4*>(out + ((size_t)t * topk + k) * H + c);
      const uint16_t* e = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] += from_bf16(e[j]);
    }
    int4 o;
    uint32_t* po = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) po[j] = to_bf16(acc[2 * j]) | uint32_t(to_bf16(acc[2 * j + 1])) << 16;
    *reinterpret_cast<int4*>(y + (size_t)t * H + c) = o;
  }
}


__global__ void __launch_bounds__(128) scatter_rows_kernel(const uint16_t* __restrict__ in, const int* __restrict__ order,
                                                           const float* __restrict__ w, uint16_t* __restrict__ out,
                                                           int H) {
  const int r = blockIdx.x;
  const float s = w ? w[r] : 1.f;
  uint16_t* o = out + size_t(order[r]) * H;
  for (int c = threadIdx.x; c < H; c += blockDim.x) o[c] = to_bf16(from_bf16(in[size_t(r) * H + c]) * s);
}

// y[t] = sum_k scale[p] * o[p] with p = inverse[t * topk + k]: reads expert-sorted rows directly.
__global__ void __launch_bounds__(256) combine_sorted_kernel(const uint16_t* __restrict__ o,
                                                             const int* __restrict__ inverse,
                                                             const float* __restrict__ scale, uint16_t* __restrict__ y,
                                                             int topk, int H, const int* limit) {
  cutlass::arch::wait_on_dependent_grids();
  const int t = blockIdx.x, n = limit ? *limit : INT_MAX;
  for (int c = threadIdx.x; c < H / 8; c += blockDim.x) {
    float acc[8] = {};
    for (int k = 0; k < topk; ++k) {
      const int p = inverse[t * topk + k];
      if (p >= n) continue;  // another GPU adds this expert's share
      const float s = scale[p];
      const uint4 v = reinterpret_cast<const uint4*>(o + size_t(p) * H)[c];
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[2 * j] += __uint_as_float(w[j] << 16) * s;
        acc[2 * j + 1] += __uint_as_float(w[j] & 0xffff0000u) * s;
      }
    }
    uint32_t r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) r[j] = to_bf16(acc[2 * j]) | uint32_t(to_bf16(acc[2 * j + 1])) << 16;
    reinterpret_cast<uint4*>(y + size_t(t) * H)[c] = make_uint4(r[0], r[1], r[2], r[3]);
  }
}

// Router: the k largest logits per token and the softmax over them, which equals a softmax over all experts with the k
// winners renormalized. One warp per token; each lane looks after every 32nd expert. Ties go to the lower id.
template <class T>
__global__ void __launch_bounds__(256)
    topk_kernel(const T* __restrict__ logits, int n, int E, int k, int* __restrict__ ids, float* __restrict__ p) {
  cutlass::arch::launch_dependent_grids();
  cutlass::arch::wait_on_dependent_grids();
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= n) return;
  float v[kMaxExperts / 32];
  const int mine = (E - lane + 31) / 32;
  for (int i = 0; i < mine; ++i) {
    const T x = logits[size_t(t) * E + 32 * i + lane];
    if constexpr (sizeof(T) == 2) v[i] = from_bf16(x); else v[i] = x;
    if (!(v[i] >= -FLT_MAX)) v[i] = -FLT_MAX;  // nan and -inf last
  }
  float top = 0.f, sum = 0.f, q = 0.f;
  for (int j = 0; j < k; ++j) {
    float m = -INFINITY;
    int at = 0;
    for (int i = 0; i < mine; ++i)
      if (v[i] > m) m = v[i], at = i;
    int id = 32 * at + lane;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      const float o = __shfl_xor_sync(0xffffffffu, m, d);
      const int oi = __shfl_xor_sync(0xffffffffu, id, d);
      if (o > m || (o == m && oi < id)) m = o, id = oi;
    }
    if ((id & 31) == lane) v[id >> 5] = -INFINITY;
    if (j == 0) top = m;
    const float e = __expf(m - top);
    sum += e;
    if (j % 32 == lane) ids[size_t(t) * k + j] = id, q = e;  // k is at most 32
  }
  if (lane < k) p[size_t(t) * k + lane] = q / sum;
}

}  // namespace

void topk_softmax(const void* logits, bool bf16, int T, int E, int k, int* ids, float* p, bool pdl, cudaStream_t st) {
  if (bf16)
    launch(topk_kernel<uint16_t>, (T + 7) / 8, 256, st, pdl, (const uint16_t*)logits, T, E, k, ids, p);
  else
    launch(topk_kernel<float>, (T + 7) / 8, 256, st, pdl, (const float*)logits, T, E, k, ids, p);
}

void combine_sorted(const void* o, const int* inverse, const float* scale, void* y, int T, int topk, int H,
                    const int* limit, bool pdl, cudaStream_t st) {
  launch(combine_sorted_kernel, T, H >= 2048 ? 256 : (H / 8 + 31) / 32 * 32, st, pdl, (const uint16_t*)o, inverse, scale, (uint16_t*)y, topk, H, limit);
}

void route(const int* ids, const float* w, int n, int E, int base, int topk, int* hist, int* offsets, int* order, int* a_rows,
           float* sorted_w, int* pad, int* sf_row, int* inverse, bool pdl, cudaStream_t st) {
  if (n <= kRouteOne) {
    launch_with(int((kOneW * (E + 1) + 2 * E) * sizeof(int)), route_one_kernel, 1, kOneT, st, pdl, ids, w, n, E, base, topk, offsets, order, a_rows, sorted_w, pad, sf_row, inverse);
    return;
  }
  const int nb = route_blocks(n), c = route_chunk(n);
  launch_with(int(E * sizeof(int)), hist_kernel, nb, kThreads, st, pdl, ids, n, c, E, base, hist);
  launch(scan_kernel, 1, kMaxExperts, st, pdl, hist, nb, E, offsets, pad);
  launch_with(int((kWarps * (E + 1) + E) * sizeof(int)), scatter_kernel, nb, kThreads, st, pdl, ids, w, n, c, E, base, topk, hist, order, a_rows, sorted_w, offsets, pad, sf_row, inverse);
}

void scatter_rows(const void* in, const int* order, const float* w, void* out, int rows, int H, cudaStream_t st) {
  scatter_rows_kernel<<<rows, 128, 0, st>>>((const uint16_t*)in, order, w, (uint16_t*)out, H);
}

void combine(const void* out, void* y, int T, int topk, int H, cudaStream_t st) {
  combine_kernel<<<T, 128, 0, st>>>((const uint16_t*)out, (uint16_t*)y, topk, H);
}

}  // namespace bme
