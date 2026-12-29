#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <string>
#include <vector>

namespace bme {

// One grouped GEMM: for every expert e, out[off[e]:off[e+1]] = alpha[e] * A[off[e]:off[e+1]] @ W[e]^T.
// Pointers are device pointers unless noted.
// Which part of a grouped GEMM to launch. Arguments depend only on routing, so they can be prepared early.
enum class Part { All = 0, Prepare = 1, Multiply = 2 };

struct GemmArgs {
  int E = 0, N = 0, K = 0;
  const int* offsets = nullptr;      // [E+1] token rows per expert, prefix sum
  const int* pad_offsets = nullptr;  // [E+1] same, each expert padded to 128 rows (FP4 scales only)
  const void* a = nullptr;           // [T, K]
  const void* a_sf = nullptr;        // FP4 only
  const void* w = nullptr;           // [E, N, K]
  const void* w_sf = nullptr;        // FP4 only
  const float* alpha = nullptr;      // [E]
  void* out = nullptr;               // [T, N] bf16
  void* ws = nullptr;
  size_t ws_bytes = 0;
  int sm_count = 0;                  // host: SMs to use, 0 = all
  int cluster_m = 1, cluster_n = 1;  // host: preferred cluster shape
  bool raster_n = false;             // host: rasterize tiles along N first
  int min_rows = 0;                  // host: only experts with min_rows <= rows < max_rows are computed;
  int max_rows = 1 << 30;            //       the others get an empty problem (decided on the GPU)
  Part part = Part::All;
  bool pdl = false;                  // host: programmatic dependent launch, start setup while the previous kernel ends
  bool reuse_init = false;           // host: skip the TMA descriptor upload (same shapes and workspace)
};

struct GemmKernelBase {
  virtual ~GemmKernelBase() = default;
  virtual std::string name() const = 0;
  virtual bool fp4() const = 0;
  virtual int sms_per_tile() const = 0;
  virtual int stages() const = 0;  // K-chunks buffered in shared memory
  virtual size_t workspace(const GemmArgs&) const = 0;
  virtual void run(const GemmArgs&, cudaStream_t) const = 0;  // throws on failure
};

std::vector<const GemmKernelBase*>& registry();
struct Register {
  explicit Register(const GemmKernelBase* k) { registry().push_back(k); }
};

}  // namespace bme
