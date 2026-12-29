#pragma once
#include <cuda_runtime.h>
namespace bme {
constexpr int kMaxExperts = 512;
constexpr int kRouteOne = 4096;  // up to this many pairs, one block does all of the routing
// Pairs per block in the histogram and scatter passes. A block works through its chunk 256 pairs at a time, and the
// scan reads one row per block, so aim for at most 32 blocks with short chunks.
inline int route_chunk(int n) {
  const int c = (n / 32 + 256) / 256 * 256;
  return c < 4096 ? c : 4096;
}
inline int route_blocks(int n) { return (n + route_chunk(n) - 1) / route_chunk(n); }  // hist needs route_blocks(n) * E ints
// base < 0: this GPU owns all E experts. Otherwise it owns ids base .. base + E - 2, and pairs for other GPUs come last.
void route(const int* ids, const float* w, int n, int E, int base, int topk, int* hist, int* offsets, int* order, int* a_rows,
           float* sorted_w, int* pad, int* sf_row, int* inverse, bool pdl, cudaStream_t st);
void combine_sorted(const void* o, const int* inverse, const float* scale, void* y, int T, int topk, int H,
                    const int* limit, bool pdl, cudaStream_t st);
void scatter_rows(const void* in, const int* order, const float* w, void* out, int rows, int H, cudaStream_t st);
void combine(const void* out, void* y, int T, int topk, int H, cudaStream_t st);
// ids and p [T, k], best first; k <= 32.
void topk_softmax(const void* logits, bool bf16, int T, int E, int k, int* ids, float* p, bool pdl, cudaStream_t st);
}  // namespace bme
