#pragma once
#include <cuda_runtime.h>
namespace bme {
// Expert ids come from device data the host never sees. An id outside [0, E) would index memory out of bounds, so it is
// clamped: a corrupt router gives a wrong layout, never a fault.
// base >= 0 selects expert parallelism: this GPU owns ids base .. base + E - 2, and everything else is sorted last, as
// expert E - 1.
__device__ __forceinline__ int clamp_id(int id, int E, int base) {
  if (base >= 0) return unsigned(id - base) < unsigned(E - 1) ? id - base : E - 1;
  return id < 0 ? 0 : id < E ? id : E - 1;
}
// For the fused output stage: scale[r] is the global scale of sorted row r's SwiGLU output, chosen before the multiply from
// bound[e] = max_i |gate row i| |up row i|, and post[r] = w / scale[r]. ids and w are [T, topk]. ids null: not wanted.
struct GluScales {
  const int* ids = nullptr;
  const float* w = nullptr;
  const float* bound = nullptr;
  int E = 0, base = -1;
  float *scale = nullptr, *post = nullptr;
};
// x [rows, K] (or its rows xrow[0..rows)) -> q [rows, K/2] and tiled scales. sf_row[r] is the padded row that holds r's scales;
// gidx[r] picks the global scale of row r (null: gscale[0]).
void quantize(const void* x, const int* xrow, bool bf16, long rows, int K, const int* sf_row, const float* gscale, const int* gidx,
              void* q, void* sf, cudaStream_t st);
// Fused per-row kernels (bf16 in). See quantize.cu. limit points to the number of sorted rows this GPU owns; rows past
// it are skipped (null: it owns all of them). zero: [T, K] BF16 to clear on the way, for a multiply that adds to it, or null.
void gather_quantize(const void* x, const int* inverse, int T, int topk, int K, const int* sf_row, void* q, void* sf,
                     float* inv, const int* limit, const GluScales& glu, void* zero, bool pdl, cudaStream_t st);
void swiglu_quantize(const void* gu, const float* inv_in, const float* w, int rows, int I, const int* sf_row, void* q,
                     void* sf, float* post, const int* limit, bool pdl, cudaStream_t st);
void gather_bf16(const void* x, const int* inverse, int T, int topk, int K, void* out, const int* limit, cudaStream_t st);
void swiglu_bf16(const void* gu, int rows, int I, void* out, const int* limit, bool pdl, cudaStream_t st);
void broken(int kind, void* p, long bytes, cudaStream_t st);
long sf_offset(int rows, int K, int row, int s, int sm);
}  // namespace bme
