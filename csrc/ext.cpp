#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include "gemm.h"
#include "quantize.h"

namespace bme {
std::vector<const GemmKernelBase*>& registry() {
  static std::vector<const GemmKernelBase*> r;
  return r;
}
}  // namespace bme

using at::Tensor;
using OptT = c10::optional<Tensor>;

static const bme::GemmKernelBase& find(const std::string& n) {
  for (auto* k : bme::registry())
    if (k->name() == n) return *k;
  TORCH_CHECK(false, "unknown kernel ", n);
}

static void need(const Tensor& t, const char* n, at::ScalarType ty, int64_t numel, const at::Device& d) {
  TORCH_CHECK(t.is_cuda() && t.device() == d, n, " must be on ", d);
  TORCH_CHECK(t.scalar_type() == ty, n, " must be ", ty, ", got ", t.scalar_type());
  TORCH_CHECK(t.is_contiguous(), n, " must be contiguous");
  TORCH_CHECK(t.numel() >= numel, n, " needs ", numel, " elements, got ", t.numel());
}

static int64_t workspace_bytes(const std::string& name, int E, int N, int K) {
  bme::GemmArgs g;
  g.E = E, g.N = N, g.K = K;
  return find(name).workspace(g);
}

static void grouped_gemm(const std::string& name, const Tensor& a, const OptT& a_sf, const Tensor& w,
                         const OptT& w_sf, const Tensor& offsets, const OptT& pad_offsets, const Tensor& alpha,
                         Tensor out, Tensor ws, int64_t N, int64_t K, int64_t sm_count, int64_t cluster_m,
                         int64_t cluster_n, bool raster_n, bool reuse_init) {
  const auto& k = find(name);
  const auto dev = out.device();
  const int64_t E = alpha.numel(), T = out.numel() / N;
  TORCH_CHECK(N % 8 == 0, "N must be a multiple of 8");
  need(offsets, "offsets", at::kInt, E + 1, dev);
  need(alpha, "alpha", at::kFloat, E, dev);
  need(out, "out", at::kBFloat16, T * N, dev);
  need(ws, "workspace", at::kByte, 1, dev);
  bme::GemmArgs g;
  if (k.fp4()) {
    TORCH_CHECK(K % 64 == 0, "NVFP4 needs K to be a multiple of 64");
    TORCH_CHECK(a_sf && w_sf && pad_offsets, "NVFP4 needs scales and padded offsets");
    need(a, "a", at::kByte, T * K / 2, dev);
    need(w, "w", at::kByte, E * N * K / 2, dev);
    need(*w_sf, "w_sf", at::kByte, E * ((N + 127) / 128 * 128) * (K / 16), dev);
    need(*a_sf, "a_sf", at::kByte, T * (K / 16), dev);
    need(*pad_offsets, "pad_offsets", at::kInt, E + 1, dev);
    g.a_sf = a_sf->data_ptr();
    g.w_sf = w_sf->data_ptr();
    g.pad_offsets = pad_offsets->data_ptr<int>();
  } else {
    TORCH_CHECK(K % 8 == 0, "K must be a multiple of 8");
    need(a, "a", at::kBFloat16, T * K, dev);
    need(w, "w", at::kBFloat16, E * N * K, dev);
  }
  if (T == 0) return;
  g.E = E, g.N = N, g.K = K;
  g.offsets = offsets.data_ptr<int>();
  g.a = a.data_ptr();
  g.w = w.data_ptr();
  g.alpha = alpha.data_ptr<float>();
  g.out = out.data_ptr();
  g.ws = ws.data_ptr();
  g.ws_bytes = ws.numel();
  g.sm_count = sm_count, g.cluster_m = cluster_m, g.cluster_n = cluster_n;
  g.raster_n = raster_n, g.reuse_init = reuse_init;
  k.run(g, c10::cuda::getCurrentCUDAStream(dev.index()));
}

static void quantize(const Tensor& x, const Tensor& sf_row, const Tensor& gscale, const OptT& gidx, Tensor q,
                     Tensor sf) {
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be a contiguous [rows, K] tensor");
  const int64_t rows = x.size(0), K = x.size(1);
  TORCH_CHECK(K % 64 == 0, "K must be a multiple of 64");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat, "x must be bf16 or fp32");
  need(sf_row, "sf_row", at::kInt, rows, x.device());
  need(gscale, "gscale", at::kFloat, 1, x.device());
  if (gidx) need(*gidx, "gidx", at::kInt, rows, x.device());
  need(q, "q", at::kByte, rows * K / 2, x.device());
  need(sf, "sf", at::kByte, rows * (K / 16), x.device());
  bme::quantize(x.data_ptr(), x.scalar_type() == at::kBFloat16, rows, K, sf_row.data_ptr<int>(),
                gscale.data_ptr<float>(), gidx ? gidx->data_ptr<int>() : nullptr, q.data_ptr(), sf.data_ptr(),
                c10::cuda::getCurrentCUDAStream(x.device().index()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("kernels", [] {
    std::vector<std::string> v;
    for (auto* k : bme::registry()) v.push_back(k->name());
    return v;
  });
  m.def("workspace_bytes", &workspace_bytes);
  m.def("grouped_gemm", &grouped_gemm);
  m.def("quantize", &quantize);
  m.def("sf_offset", &bme::sf_offset);  // CUTLASS's own layout, for tests
}
