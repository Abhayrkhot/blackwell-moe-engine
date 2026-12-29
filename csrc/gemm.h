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

// What a kernel writes: the product in BF16, SwiGLU of it in NVFP4, or its rows summed per token in BF16.
enum class Out { Product = 0, Glu = 1, Sum = 2 };

struct GemmArgs {
  int E = 0, N = 0, K = 0;
  const int* offsets = nullptr;      // [E+1] token rows per expert, prefix sum
  const int* pad_offsets = nullptr;  // [E+1] same, each expert padded to 128 rows (FP4 scales only)
  const void* a = nullptr;           // [T, K]
  const void* a_sf = nullptr;        // FP4 only
  const void* w = nullptr;           // [E, N, K]
  const void* w_sf = nullptr;        // FP4 only
  const float* alpha = nullptr;      // [E]
  void* out = nullptr;               // [T, N] bf16; glu: [T, N / 4] bytes of NVFP4; sum: [tokens, N] bf16
  void* out_sf = nullptr;            // glu only: scales of the output, padded like a_sf
  const float* row_in = nullptr;     // glu and sum: [T] multiplies the product of each row
  const float* row_out = nullptr;    // glu only: [T] global scale of each output row
  const int* token = nullptr;        // sum only: [T] output row each row is added to
  void* ws = nullptr;
  size_t ws_bytes = 0;
  int sm_count = 0;                  // host: SMs to use, 0 = all
  int cluster_m = 1, cluster_n = 1;  // host: preferred cluster shape
  bool raster_n = false;             // host: rasterize tiles along N first
  Part part = Part::All;
  bool pdl = false;                  // host: programmatic dependent launch, start setup while the previous kernel ends
  bool reuse_init = false;           // host: skip the TMA descriptor upload (same shapes and workspace)
};

struct GemmKernelBase {
  virtual ~GemmKernelBase() = default;
  virtual std::string name() const = 0;
  virtual bool fp4() const = 0;
  virtual Out output() const = 0;
  virtual int sm() const = 0;  // 103: B300 only; 0: B200 and B300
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
