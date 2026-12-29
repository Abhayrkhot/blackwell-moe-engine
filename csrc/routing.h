#pragma once
#include <cuda_runtime.h>
namespace bme {
constexpr int kMaxExperts = 512;
inline int route_blocks(int n) { return (n + 4095) / 4096; }  // hist needs route_blocks(n) * E ints
void route(const int* ids, const float* w, int n, int E, int topk, int* hist, int* offsets, int* order, int* a_rows,
           float* sorted_w, int* pad, int* sf_row, int* inverse, cudaStream_t st);
void combine_sorted(const void* o, const int* inverse, const float* scale, void* y, int T, int topk, int H,
                    cudaStream_t st);
void scatter_rows(const void* in, const int* order, const float* w, void* out, int rows, int H, cudaStream_t st);
void combine(const void* out, void* y, int T, int topk, int H, cudaStream_t st);
}  // namespace bme
