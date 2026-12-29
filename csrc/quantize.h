#pragma once
#include <cuda_runtime.h>
namespace bme {
// x [rows, K] (or its rows xrow[0..rows)) -> q [rows, K/2] and tiled scales. sf_row[r] is the padded row that holds r's scales;
// gidx[r] picks the global scale of row r (null: gscale[0]).
void quantize(const void* x, const int* xrow, bool bf16, long rows, int K, const int* sf_row, const float* gscale, const int* gidx,
              void* q, void* sf, cudaStream_t st);
// Fused per-row kernels (bf16 in). See quantize.cu. limit points to the number of sorted rows this GPU owns; rows past
// it are skipped (null: it owns all of them).
void gather_quantize(const void* x, const int* inverse, int T, int topk, int K, const int* sf_row, void* q, void* sf,
                     float* inv, const int* limit, cudaStream_t st);
void swiglu_quantize(const void* gu, const float* inv_in, const float* w, int rows, int I, const int* sf_row, void* q,
                     void* sf, float* post, const int* limit, bool pdl, cudaStream_t st);
void gather_bf16(const void* x, const int* inverse, int T, int topk, int K, void* out, const int* limit, cudaStream_t st);
void swiglu_bf16(const void* gu, int rows, int I, void* out, const int* limit, bool pdl, cudaStream_t st);
void broken(int kind, void* p, long bytes, cudaStream_t st);
long sf_offset(int rows, int K, int row, int s, int sm);
}  // namespace bme
