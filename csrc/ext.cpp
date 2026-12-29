#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cstring>
#include <map>
#include "exchange.h"
#include "gemm.h"
#include "quantize.h"
#include "routing.h"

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

static int need_blackwell(const at::Device& d) {
  int major = 0, minor = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d.index());
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d.index());
  TORCH_CHECK(major == 10 && (minor == 0 || minor == 3),
              "these kernels need Blackwell (compute capability 10.0 or 10.3); this GPU is ", major, ".", minor);
  return major * 10 + minor;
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
                         int64_t cluster_n, bool raster_n, bool reuse_init, int64_t part, bool pdl, const OptT& out_sf,
                         const OptT& row_in, const OptT& row_out, const OptT& token) {
  TORCH_CHECK(out.is_cuda(), "out must be on a GPU");
  const auto dev = out.device();
  const int sm = need_blackwell(dev);
  const auto& k = find(name);
  TORCH_CHECK(!k.sm() || k.sm() == sm, name, " is for sm_", k.sm(), ", this GPU is sm_", sm);
  const int64_t E = alpha.numel(), per = k.output() == bme::Out::Glu ? N / 4 : N;
  const bool glu = k.output() == bme::Out::Glu, sum = k.output() == bme::Out::Sum;
  TORCH_CHECK(!sum || (token && row_in), "summing kernels need token and row_in");
  const int64_t T = sum ? token->numel() : out.numel() / per;
  TORCH_CHECK(N > 0 && N % 16 == 0, "N must be a positive multiple of 16");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 32 == 0, "out must start on a 32-byte boundary");
  TORCH_CHECK(out.numel() % per == 0, "out must hold whole rows");
  need(offsets, "offsets", at::kInt, E + 1, dev);
  need(alpha, "alpha", at::kFloat, E, dev);
  need(out, "out", glu ? at::kByte : at::kBFloat16, sum ? 0 : T * per, dev);
  need(ws, "workspace", at::kByte, 1, dev);
  bme::GemmArgs g;
  if (sum) {
    need(*token, "token", at::kInt, T, dev);
    need(*row_in, "row_in", at::kFloat, T, dev);
    g.token = token->data_ptr<int>(), g.row_in = row_in->data_ptr<float>();
  }
  if (glu) {
    TORCH_CHECK(N % 128 == 0, "SwiGLU kernels need N, twice the inner size, to be a multiple of 128");
    TORCH_CHECK(out_sf && row_in && row_out, "SwiGLU kernels need output scales and row scales");
    need(*out_sf, "out_sf", at::kByte, (T + 127 * E + 127) / 128 * 128 * (N / 32), dev);
    need(*row_in, "row_in", at::kFloat, T, dev);
    need(*row_out, "row_out", at::kFloat, T, dev);
    g.out_sf = out_sf->data_ptr(), g.row_in = row_in->data_ptr<float>(), g.row_out = row_out->data_ptr<float>();
  }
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
  TORCH_CHECK(part >= 0 && part <= 2, "part must be 0, 1 or 2");
  g.part = bme::Part(part), g.pdl = pdl;
  k.run(g, c10::cuda::getCurrentCUDAStream(dev.index()));
}

static void quantize(const Tensor& x, const Tensor& sf_row, const Tensor& gscale, const OptT& gidx, Tensor q,
                     Tensor sf, const OptT& xrow) {
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be a contiguous [rows, K] tensor");
  const int64_t rows = xrow ? xrow->numel() : x.size(0), K = x.size(1);
  if (xrow) need(*xrow, "xrow", at::kInt, rows, x.device());
  TORCH_CHECK(K % 64 == 0, "K must be a multiple of 64");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat, "x must be bf16 or fp32");
  need(sf_row, "sf_row", at::kInt, rows, x.device());
  need(gscale, "gscale", at::kFloat, 1, x.device());
  if (gidx) need(*gidx, "gidx", at::kInt, rows, x.device());
  need(q, "q", at::kByte, rows * K / 2, x.device());
  need(sf, "sf", at::kByte, rows * (K / 16), x.device());
  bme::quantize(x.data_ptr(), xrow ? xrow->data_ptr<int>() : nullptr, x.scalar_type() == at::kBFloat16, rows, K, sf_row.data_ptr<int>(),
                gscale.data_ptr<float>(), gidx ? gidx->data_ptr<int>() : nullptr, q.data_ptr(), sf.data_ptr(),
                c10::cuda::getCurrentCUDAStream(x.device().index()));
}

static const int* limit_of(const OptT& t, const at::Device& d) {
  if (!t) return nullptr;
  need(*t, "limit", at::kInt, 1, d);
  return t->data_ptr<int>();
}

// The row kernels read and write 16 bytes at a time.
static void aligned(const Tensor& t, const char* what) {
  TORCH_CHECK(t.is_contiguous() && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, what,
              " must be contiguous and start on a 16-byte boundary");
}

static cudaStream_t stream(const Tensor& t) { return c10::cuda::getCurrentCUDAStream(t.device().index()); }

static std::vector<Tensor> route(const Tensor& ids, const Tensor& w, int64_t E, int64_t base, bool pdl) {
  TORCH_CHECK(ids.dim() == 2 && w.sizes() == ids.sizes(), "ids and weights must be [T, topk]");
  TORCH_CHECK(E >= 1 && E <= bme::kMaxExperts, "1 to ", bme::kMaxExperts, " experts");
  const int64_t n = ids.numel();
  need(ids, "ids", at::kInt, n, ids.device());
  need(w, "weights", at::kFloat, n, ids.device());
  Tensor off = n ? at::empty({E + 1}, ids.options()) : at::zeros({E + 1}, ids.options()), ord = at::empty({n}, ids.options());
  Tensor rows = at::empty({n}, ids.options()), sw = at::empty({n}, w.options());
  Tensor pad = n ? at::empty({E + 1}, ids.options()) : at::zeros({E + 1}, ids.options()), sfr = at::empty({n}, ids.options());
  Tensor inv = at::empty({n}, ids.options());
  if (n) {
    Tensor hist = at::empty({bme::route_blocks(n) * E}, ids.options());
    bme::route(ids.data_ptr<int>(), w.data_ptr<float>(), n, E, base, ids.size(1), hist.data_ptr<int>(), off.data_ptr<int>(),
               ord.data_ptr<int>(), rows.data_ptr<int>(), sw.data_ptr<float>(), pad.data_ptr<int>(), sfr.data_ptr<int>(), inv.data_ptr<int>(), pdl, stream(ids));
  }
  return {off, ord, rows, sw, pad, sfr, inv};
}

static std::vector<Tensor> topk_softmax(const Tensor& logits, int64_t k, bool pdl) {
  TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.is_contiguous(), "logits must be a contiguous [T, E] GPU tensor");
  const auto ty = logits.scalar_type();
  TORCH_CHECK(ty == at::kBFloat16 || ty == at::kFloat, "logits must be bf16 or fp32");
  const int64_t T = logits.size(0), E = logits.size(1);
  TORCH_CHECK(E <= bme::kMaxExperts && k >= 1 && k <= std::min<int64_t>(E, 32), "1 <= k <= min(E, 32)");
  Tensor ids = at::empty({T, k}, logits.options().dtype(at::kInt)), p = at::empty({T, k}, logits.options().dtype(at::kFloat));
  if (T) bme::topk_softmax(logits.data_ptr(), ty == at::kBFloat16, T, E, k, ids.data_ptr<int>(), p.data_ptr<float>(), pdl, stream(logits));
  return {ids, p};
}

// Expert outputs in sorted order -> weighted sum per token.
static Tensor gather_tokens(const Tensor& o, const Tensor& order, const Tensor& w, int64_t topk) {
  const int64_t S = o.size(0), H = o.size(1);
  need(o, "o", at::kBFloat16, S * H, o.device());
  need(order, "order", at::kInt, S, o.device());
  need(w, "w", at::kFloat, S, o.device());
  TORCH_CHECK(H % 8 == 0 && S % topk == 0, "bad shape");
  Tensor tmp = at::empty({S, H}, o.options()), y = at::empty({S / topk, H}, o.options());
  if (S) {
    bme::scatter_rows(o.data_ptr(), order.data_ptr<int>(), w.data_ptr<float>(), tmp.data_ptr(), S, H, stream(o));
    bme::combine(tmp.data_ptr(), y.data_ptr(), S / topk, topk, H, stream(o));
  }
  return y;
}

static int64_t sf_bytes_check(const Tensor& sf, int64_t rows, int64_t E, int64_t K) {
  // the caller sizes scales for the worst padding, 127 extra rows per expert
  TORCH_CHECK(sf.numel() >= (rows + 127 * E + 127) / 128 * 128 * (K / 16), "scale buffer too small");
  return rows;
}

// x [T, K] -> expert-sorted NVFP4 rows; inverse [T * topk] is the sorted position of every (token, k).
static void gather_quantize(const Tensor& x, const Tensor& inverse, const Tensor& sf_row, Tensor q, Tensor sf,
                            Tensor inv, int64_t E, const OptT& limit, bool pdl, const OptT& ids, const OptT& w,
                            const OptT& bound, int64_t base, const OptT& scale, const OptT& post, const OptT& zero) {
  const auto d = x.device();
  TORCH_CHECK(x.dim() == 2, "x must be [T, K]");
  const int64_t T = x.size(0), S = inverse.numel(), K = x.size(1);
  TORCH_CHECK(K % 64 == 0, "K must be a multiple of 64");
  TORCH_CHECK(T ? S % T == 0 : S == 0, "inverse must hold topk entries per token");
  need(x, "x", at::kBFloat16, 0, d);
  aligned(x, "x");
  need(inverse, "inverse", at::kInt, S, d);
  need(sf_row, "sf_row", at::kInt, S, d);
  need(q, "q", at::kByte, S * K / 2, d);
  need(sf, "sf", at::kByte, 0, d);
  need(inv, "inv", at::kFloat, S, d);
  bme::GluScales glu;
  if (ids) {
    TORCH_CHECK(w && bound && scale && post, "the SwiGLU scales need ids, w, bound, scale and post");
    need(*ids, "ids", at::kInt, S, d);
    need(*w, "w", at::kFloat, S, d);
    need(*bound, "bound", at::kFloat, E, d);
    need(*scale, "scale", at::kFloat, S, d);
    need(*post, "post", at::kFloat, S, d);
    glu = {ids->data_ptr<int>(), w->data_ptr<float>(), bound->data_ptr<float>(), int(base >= 0 ? E + 1 : E), int(base),
           scale->data_ptr<float>(), post->data_ptr<float>()};
  }
  if (zero) {
    need(*zero, "zero", at::kBFloat16, T * K, d);
    aligned(*zero, "zero");
  }
  if (sf_bytes_check(sf, S, E, K))
    bme::gather_quantize(x.data_ptr(), inverse.data_ptr<int>(), T, S / T, K, sf_row.data_ptr<int>(), q.data_ptr(),
                         sf.data_ptr(), inv.data_ptr<float>(), limit_of(limit, d), glu, zero ? zero->data_ptr() : nullptr, pdl, stream(x));
}

static void swiglu_quantize(const Tensor& gu, const Tensor& inv, const Tensor& w, const Tensor& sf_row, Tensor q,
                            Tensor sf, Tensor post, int64_t E, const OptT& limit, bool pdl) {
  const auto d = gu.device();
  const int64_t S = gu.size(0), I = gu.size(1) / 2;
  TORCH_CHECK(I % 64 == 0, "I must be a multiple of 64");
  need(gu, "gu", at::kBFloat16, 0, d);
  aligned(gu, "gu");
  need(inv, "inv", at::kFloat, S, d);
  need(w, "w", at::kFloat, S, d);
  need(sf_row, "sf_row", at::kInt, S, d);
  need(q, "q", at::kByte, S * I / 2, d);
  need(sf, "sf", at::kByte, 0, d);
  need(post, "post", at::kFloat, S, d);
  if (sf_bytes_check(sf, S, E, I))
    bme::swiglu_quantize(gu.data_ptr(), inv.data_ptr<float>(), w.data_ptr<float>(), S, I, sf_row.data_ptr<int>(),
                         q.data_ptr(), sf.data_ptr(), post.data_ptr<float>(), limit_of(limit, d), pdl, stream(gu));
}

static void gather_bf16(const Tensor& x, const Tensor& inverse, Tensor out, const OptT& limit) {
  TORCH_CHECK(x.dim() == 2, "x must be [T, K]");
  const int64_t T = x.size(0), S = inverse.numel(), K = x.size(1);
  TORCH_CHECK(K % 8 == 0, "K must be a multiple of 8");
  TORCH_CHECK(T ? S % T == 0 : S == 0, "inverse must hold topk entries per token");
  need(x, "x", at::kBFloat16, 0, x.device());
  aligned(x, "x");
  aligned(out, "out");
  need(inverse, "inverse", at::kInt, S, x.device());
  need(out, "out", at::kBFloat16, S * K, x.device());
  if (S) bme::gather_bf16(x.data_ptr(), inverse.data_ptr<int>(), T, S / T, K, out.data_ptr(), limit_of(limit, x.device()), stream(x));
}

static void swiglu_bf16(const Tensor& gu, Tensor out, const OptT& limit, bool pdl) {
  const int64_t S = gu.size(0), I = gu.size(1) / 2;
  TORCH_CHECK(I % 16 == 0, "I must be a multiple of 16");
  need(gu, "gu", at::kBFloat16, 0, gu.device());
  aligned(gu, "gu");
  aligned(out, "out");
  need(out, "out", at::kBFloat16, S * I, gu.device());
  if (S) bme::swiglu_bf16(gu.data_ptr(), S, I, out.data_ptr(), limit_of(limit, gu.device()), pdl, stream(gu));
}

static Tensor combine_sorted(const Tensor& o, const Tensor& inverse, const Tensor& scale, int64_t topk,
                             const OptT& limit, bool pdl) {
  const int64_t S = o.size(0), H = o.size(1);
  need(o, "o", at::kBFloat16, S * H, o.device());
  need(inverse, "inverse", at::kInt, S, o.device());
  need(scale, "scale", at::kFloat, S, o.device());
  TORCH_CHECK(H % 8 == 0 && topk > 0 && S % topk == 0, "H must be a multiple of 8 and rows of topk");
  aligned(o, "o");
  Tensor y = at::empty({S / topk, H}, o.options());
  if (S)
    bme::combine_sorted(o.data_ptr(), inverse.data_ptr<int>(), scale.data_ptr<float>(), y.data_ptr(), S / topk, topk, H, limit_of(limit, o.device()), pdl,
                        stream(o));
  return y;
}

// The buffers may live on other GPUs. An undefined one is left out.
static bme::Peers peers(const std::vector<OptT>& v, int64_t numel, at::ScalarType ty = at::kBFloat16) {
  TORCH_CHECK(v.size() <= size_t(bme::kMaxPeers), "at most ", bme::kMaxPeers, " GPUs");
  bme::Peers p;
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i]) {
      need(*v[i], "peer buffer", ty, numel, v[i]->device());
      if (ty == at::kBFloat16) aligned(*v[i], "peer buffer");
      p.p[i] = v[i]->data_ptr();
    }
  return p;
}
// Memory of another process, mapped so that kernels on the current GPU can use it, even if it is another GPU's. PyTorch's own sharing
// maps it for the GPU that owns it only. handle and offset come from UntypedStorage._share_cuda_().
static Tensor open_peer(const std::string& handle, int64_t offset, std::vector<int64_t> shape, bool ints) {
  cudaIpcMemHandle_t h;
  // PyTorch puts its own two bytes in front: a version, and 'c' for memory from cudaMalloc
  TORCH_CHECK(handle.size() == sizeof h + 2 && handle[1] == 'c', "bad handle of ", handle.size(), " bytes");
  std::memcpy(&h, handle.data() + 2, sizeof h);
  void* base = nullptr;
  const cudaError_t e = cudaIpcOpenMemHandle(&base, h, cudaIpcMemLazyEnablePeerAccess);
  TORCH_CHECK(e == cudaSuccess, "cannot map the memory of another GPU: ", cudaGetErrorString(e));
  return at::from_blob(static_cast<char*>(base) + offset, shape, [base](void*) { cudaIpcCloseMemHandle(base); },
                       at::TensorOptions().dtype(ints ? at::kInt : at::kBFloat16).device(at::kCUDA));
}
static void check_exchange(const Tensor& x, const Tensor& ids, const Tensor& owner) {
  TORCH_CHECK(x.dim() == 2 && x.size(1) % 8 == 0 && ids.dim() == 2 && ids.size(0) == x.size(0), "need [T, H] rows and [T, k] ids");
  need(x, "rows", at::kBFloat16, 0, x.device());
  aligned(x, "rows");
  need(ids, "ids", at::kInt, 0, x.device());
  need(owner, "owner", at::kInt, 1, x.device());
}
static void push_tokens(const Tensor& x, const Tensor& ids, const Tensor& w, const Tensor& owner, const std::vector<OptT>& to,
                        const std::vector<OptT>& route, int64_t gap) {
  check_exchange(x, ids, owner);
  need(w, "weights", at::kFloat, ids.numel(), x.device());
  TORCH_CHECK(ids.size(1) <= 32 && gap >= ids.numel(), "at most 32 experts per token, and room for all pairs");
  if (x.numel()) bme::push_tokens(x.data_ptr(), ids.data_ptr<int>(), w.data_ptr<float>(), owner.data_ptr<int>(), peers(to, x.numel()),
                                  peers(route, gap + ids.numel(), at::kInt), gap, x.size(0), ids.size(1),
                                  x.size(1), owner.numel(), stream(x));
}
static void fence(const std::vector<OptT>& flags, int64_t me) {
  const int64_t n = flags.size();
  TORCH_CHECK(me >= 0 && me < n, "me must be one of the GPUs");
  for (auto& t : flags) TORCH_CHECK(t, "every GPU's flags are needed");
  bme::fence(peers(flags, n, at::kInt), me, n, stream(*flags[me]));
}
static void push_sums(const Tensor& y, const Tensor& ids, const Tensor& owner, const std::vector<OptT>& home, int64_t me) {
  check_exchange(y, ids, owner);
  const int64_t n = home.size();
  TORCH_CHECK(n && y.size(0) % n == 0 && me >= 0 && me < n, "y must hold the tokens of all GPUs");
  if (y.numel()) bme::push_sums(y.data_ptr(), ids.data_ptr<int>(), owner.data_ptr<int>(), peers(home, y.numel() / n), me, n, y.size(0) / n,
                                ids.size(1), y.size(1), owner.numel(), stream(y));
}
static void sum_shares(const std::vector<OptT>& from, const Tensor& ids, const Tensor& owner, Tensor out) {
  check_exchange(out, ids, owner);
  for (auto& t : from) TORCH_CHECK(t, "every share is needed");
  if (out.numel()) bme::sum_shares(peers(from, out.numel()), ids.data_ptr<int>(), owner.data_ptr<int>(), out.data_ptr(), out.size(0), ids.size(1),
                                   out.size(1), owner.numel(), stream(out));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("kernels", [](int sm, int output) {  // the kernels that run on sm_100 or sm_103
    std::vector<std::string> v;
    for (auto* k : bme::registry())
      if ((!k->sm() || k->sm() == sm) && int(k->output()) == output) v.push_back(k->name());
    return v;
  });
  m.def("stages", [] {
    std::map<std::string, int> v;
    for (auto* k : bme::registry()) v[k->name()] = k->stages();
    return v;
  });
  m.def("workspace_bytes", &workspace_bytes);
  m.def("grouped_gemm", &grouped_gemm);
  m.def("quantize", &quantize);
  m.def("open_peer", [](py::bytes h, int64_t offset, std::vector<int64_t> shape, bool ints) { return open_peer(h, offset, shape, ints); });
  m.def("push_tokens", &push_tokens);
  m.def("fence", &fence);
  m.def("push_sums", &push_sums);
  m.def("sum_shares", &sum_shares);
  m.def("route", &route);
  m.def("topk_softmax", &topk_softmax);
  m.def("gather_quantize", &gather_quantize);
  m.def("swiglu_quantize", &swiglu_quantize);
  m.def("gather_bf16", &gather_bf16);
  m.def("swiglu_bf16", &swiglu_bf16);
  m.def("combine_sorted", &combine_sorted);
  m.def("gather_tokens", &gather_tokens);
  m.def("broken", [](int kind, Tensor t) {  // planted bugs, for the sanitizer stage
    bme::broken(kind, t.data_ptr(), t.nbytes(), stream(t));
  });
  m.def("sf_offset", &bme::sf_offset);  // CUTLASS's own layout, for tests
}
