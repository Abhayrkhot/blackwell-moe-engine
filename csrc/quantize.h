#pragma once
#include <cuda_runtime.h>
namespace bme {
// x [rows, K] (or its rows xrow[0..rows)) -> q [rows, K/2] and tiled scales. sf_row[r] is the padded row that holds r's scales;
// gidx[r] picks the global scale of row r (null: gscale[0]).
void quantize(const void* x, const int* xrow, bool bf16, long rows, int K, const int* sf_row, const float* gscale, const int* gidx,
              void* q, void* sf, cudaStream_t st);
long sf_offset(int rows, int K, int row, int s);
}  // namespace bme
