// CUTLASS 3.x grouped GEMM instances for Blackwell (SM103 NVFP4 "ultra" and BF16).
// Everything per expert (sizes, pointers, strides, scale layouts) is written by a small GPU kernel, so
// token counts never have to visit the host.
#pragma once
#include <stdexcept>
#include "gemm.h"

#include "cutlass/cutlass.h"
#include "cutlass/arch/grid_dependency_control.h"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && !defined(CUTLASS_GDC_ENABLED)
#error "Without CUTLASS_ENABLE_GDC_FOR_SM100 the dependency waits compile to nothing and pdl=True is a data race."
#endif
#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

// Two orientations of the same product:
//   normal   D[rows, N] = tokens (M side) x weights (N side)
//   swapped  D^T[N, rows] = weights (M side) x tokens (N side), D stored column-major, so the bytes are the same.
// A tile spans at least 128 M-side rows; in BF16 it can be 64 wide on the N side (NVFP4 scales need 128). There, the
// normal orientation spends most of its token buffer on padding, and swapping frees space for more weight chunks.
namespace bme {

inline void cuda_ok(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
inline void cutlass_ok(cutlass::Status s, const char* what) {
  if (s != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string(what) + ": " + cutlassGetStatusString(s));
}

// How a kernel reads weights ahead of shared memory (patches/cutlass-4.9.1-prefetch.patch).
enum class Ahead { None, Rolling, Burst };

template <bool TwoSm, int TileN, bool Swap = false, Ahead A = Ahead::None>
struct Fp4Traits {
  static constexpr bool kSwap = Swap;
  static constexpr bool kFp4 = true;
  using Arch = cutlass::arch::Sm103;
  using OpClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using Elem = cutlass::float_e2m1_t;
  using InA = cute::tuple<cutlass::float_e2m1_t, cutlass::float_ue4m3_t>;
  using InB = InA;
  static constexpr int kAlignIn = 32;
  using Tile = cute::Shape<cute::Int<TwoSm ? 256 : 128>, cute::Int<TileN>, cute::Int<768>>;
  template <class None, class Rolling, class Burst>
  using Pick = std::conditional_t<A == Ahead::None, None, std::conditional_t<A == Ahead::Rolling, Rolling, Burst>>;
  using Sched = std::conditional_t<
      TwoSm,
      Pick<cutlass::gemm::KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103,
           cutlass::gemm::KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103Rolling,
           cutlass::gemm::KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103Burst>,
      Pick<cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103,
           cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103Rolling,
           cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103Burst>>;
};

template <bool TwoSm, int TileN, bool Swap = false>
struct Bf16Traits {
  static constexpr bool kSwap = Swap;
  static constexpr bool kFp4 = false;
  using Arch = cutlass::arch::Sm100;
  using OpClass = cutlass::arch::OpClassTensorOp;
  using Elem = cutlass::bfloat16_t;
  using InA = cutlass::bfloat16_t;
  using InB = cutlass::bfloat16_t;
  static constexpr int kAlignIn = 8;
  using Tile = cute::Shape<cute::Int<TwoSm ? 256 : 128>, cute::Int<TileN>, cute::Int<64>>;
  using Sched = std::conditional_t<TwoSm, cutlass::gemm::KernelPtrArrayTmaWarpSpecialized2SmSm100,
                                   cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmSm100>;
};

// Per-expert argument arrays, written on the GPU.
template <class PS, class SA, class SB, class SD, class LSF>
struct Arrays {
  PS* shape;
  const void **pa, **pb, **psa, **psb;
  void** pd;
  const float** palpha;
  SA* sa;
  SB* sb;
  SD* sd;
  LSF *la, *lb;
};

template <class SfConfig, bool Fp4, bool Swap, class Arr, class SA, class SB, class SD>
__global__ void prep_kernel(Arr o, int E, int N, int K, int Npad, const int* off, const int* poff,
                            const char* a, const char* asf, const char* w, const char* wsf, char* d,
                            const float* alpha, int min_rows, int max_rows, SA sa, SB sb, SD sd) {
  cutlass::arch::launch_dependent_grids();  // a dependent GEMM may begin its setup; it waits before reading
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= E) return;
  const long r0 = off[e];
  int M = off[e + 1] - off[e];
  if (M < min_rows || M >= max_rows) M = 0;
  const long row_bytes = Fp4 ? K / 2 : 2L * K;
  const void* tok = a + r0 * row_bytes;
  const void* wts = w + long(e) * N * row_bytes;
  o.shape[e] = Swap ? cute::make_shape(N, M, K) : cute::make_shape(M, N, K);
  o.pa[e] = Swap ? wts : tok;
  o.pb[e] = Swap ? tok : wts;
  o.pd[e] = d + r0 * N * 2;
  o.palpha[e] = alpha + e;
  o.sa[e] = sa;
  o.sb[e] = sb;
  o.sd[e] = sd;
  if constexpr (Fp4) {
    const void* tsf = asf + long(poff[e]) * (K / 16);
    const void* wsf_e = wsf + long(e) * Npad * (K / 16);
    o.psa[e] = Swap ? wsf_e : tsf;
    o.psb[e] = Swap ? tsf : wsf_e;
    auto sh = cute::make_shape(Swap ? N : M, Swap ? M : N, K, 1);
    o.la[e] = SfConfig::tile_atom_to_shape_SFA(sh);
    o.lb[e] = SfConfig::tile_atom_to_shape_SFB(sh);
  }
}

struct NoSf {
  using LayoutSF = int;
};

template <class T, bool TwoSm>
struct Kernel final : GemmKernelBase {
  using Problem = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;
  using Shape3 = typename Problem::UnderlyingProblemShape;
  using ElemD = cutlass::bfloat16_t;
  using RowMajor = cutlass::layout::RowMajor;
  using ColMajor = cutlass::layout::ColumnMajor;
  using LayoutD = std::conditional_t<T::kSwap, ColMajor, RowMajor>;
  using Cluster = cute::Shape<int, int, cute::_1>;
  using EpiSched = std::conditional_t<TwoSm, cutlass::epilogue::PtrArrayNoSmemWarpSpecialized2Sm,
                                      cutlass::epilogue::PtrArrayNoSmemWarpSpecialized1Sm>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      typename T::Arch, typename T::OpClass, typename T::Tile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, ElemD, LayoutD*, 8, ElemD, LayoutD*, 8,
      EpiSched>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      typename T::Arch, typename T::OpClass, typename T::InA, RowMajor*, T::kAlignIn, typename T::InB, ColMajor*,
      T::kAlignIn, float, typename T::Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
      typename T::Sched>::CollectiveOp;
  using GK = cutlass::gemm::kernel::GemmUniversal<Problem, Main, Epi>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GK>;
  using SA = typename GK::InternalStrideA;
  using SB = typename GK::InternalStrideB;
  using SD = typename GK::InternalStrideD;

  template <class M, bool F>
  struct SfOf { using type = NoSf; };
  template <class M>
  struct SfOf<M, true> { using type = typename M::Sm1xxBlkScaledConfig; };
  using SfCfg = typename SfOf<Main, T::kFp4>::type;
  using LSF = typename SfCfg::LayoutSF;
  using Arr = Arrays<Shape3, SA, SB, SD, LSF>;

  std::string nm;
  explicit Kernel(std::string n) : nm(std::move(n)) {}
  std::string name() const override { return nm; }
  bool fp4() const override { return T::kFp4; }
  int sms_per_tile() const override { return TwoSm ? 2 : 1; }
  int stages() const override { return Gemm::kStages; }

  static size_t up(size_t x) { return (x + 255) & ~size_t(255); }

  static Arr carve(char* p, int E, size_t* used) {
    Arr a{};
    char* s = p;
    auto take = [&](size_t bytes) { char* r = p; p += up(bytes); return r; };
    a.shape = (Shape3*)take(E * sizeof(Shape3));
    a.pa = (const void**)take(E * 8);
    a.pb = (const void**)take(E * 8);
    a.psa = (const void**)take(E * 8);
    a.psb = (const void**)take(E * 8);
    a.pd = (void**)take(E * 8);
    a.palpha = (const float**)take(E * 8);
    a.sa = (SA*)take(E * sizeof(SA));
    a.sb = (SB*)take(E * sizeof(SB));
    a.sd = (SD*)take(E * sizeof(SD));
    a.la = (LSF*)take(E * sizeof(LSF));
    a.lb = (LSF*)take(E * sizeof(LSF));
    *used = p - s;
    return a;
  }

  typename Gemm::Arguments cutlass_args(const GemmArgs& g, const Arr& r) const {
    cutlass::KernelHardwareInfo hw;
    int dev = 0;
    cuda_ok(cudaGetDevice(&dev), "cudaGetDevice");
    hw.device_id = dev;
    hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(dev);
    if (g.sm_count > 0 && g.sm_count < hw.sm_count) hw.sm_count = g.sm_count;
    int cm = g.cluster_m < (TwoSm ? 2 : 1) ? (TwoSm ? 2 : 1) : g.cluster_m;
    hw.cluster_shape = dim3(cm, g.cluster_n, 1);
    hw.cluster_shape_fallback = dim3(TwoSm ? 2 : 1, 1, 1);
    typename GK::TileSchedulerArguments sched;
    sched.raster_order = g.raster_n ? cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN
                                    : cutlass::gemm::kernel::detail::RasterOrderOptions::AlongM;
    decltype(std::declval<typename Gemm::Arguments>().epilogue.thread) fus{};
    fus.alpha = 0;
    fus.alpha_ptr = nullptr;
    fus.alpha_ptr_array = r.palpha;
    fus.beta = 0;
    fus.beta_ptr = nullptr;
    fus.beta_ptr_array = nullptr;
    using E_ = typename T::Elem;
    using SF = cutlass::float_ue4m3_t;
    auto ca = (const E_**)r.pa;
    auto cb = (const E_**)r.pb;
    auto cd = (ElemD**)r.pd;
    auto cc = (const ElemD**)r.pd;
    if constexpr (T::kFp4) {
      return {cutlass::gemm::GemmUniversalMode::kGrouped,
              {g.E, r.shape, nullptr},
              {ca, r.sa, cb, r.sb, (const SF**)r.psa, r.la, (const SF**)r.psb, r.lb},
              {fus, cc, r.sd, cd, r.sd},
              hw,
              sched};
    } else {
      return {cutlass::gemm::GemmUniversalMode::kGrouped,
              {g.E, r.shape, nullptr},
              {ca, r.sa, cb, r.sb},
              {fus, cc, r.sd, cd, r.sd},
              hw,
              sched};
    }
  }

  size_t workspace(const GemmArgs& g) const override {
    size_t used;
    Arr r = carve((char*)256, g.E, &used);
    return used + up(Gemm::get_workspace_size(cutlass_args(g, r)));
  }

  void run(const GemmArgs& g, cudaStream_t st) const override {
    size_t used;
    Arr r = carve((char*)g.ws, g.E, &used);
    auto args = cutlass_args(g, r);
    if (used + Gemm::get_workspace_size(args) > g.ws_bytes) throw std::runtime_error("workspace too small");
    SA sa = cutlass::make_cute_packed_stride(SA{}, {g.N, g.K, 1});
    SB sb = cutlass::make_cute_packed_stride(SB{}, {g.N, g.K, 1});
    SD sd = cutlass::make_cute_packed_stride(SD{}, {g.N, g.N, 1});
    if (g.part != Part::Multiply) {
    prep_kernel<SfCfg, T::kFp4, T::kSwap><<<(g.E + 127) / 128, 128, 0, st>>>(
        r, g.E, g.N, g.K, (g.N + 127) / 128 * 128, g.offsets, g.pad_offsets, (const char*)g.a, (const char*)g.a_sf,
        (const char*)g.w, (const char*)g.w_sf, (char*)g.out, g.alpha, g.min_rows, g.max_rows, sa, sb, sd);
    cuda_ok(cudaGetLastError(), "prep kernel");
    }
    if (g.part == Part::Prepare) return;
    Gemm gemm;
    cutlass_ok(Gemm::can_implement(args), "can_implement");
    void* cws = (char*)g.ws + used;
    // With reuse_init the TMA descriptor templates already in the workspace are kept.
    cutlass_ok(g.reuse_init ? gemm.update(args, cws) : gemm.initialize(args, cws, st), "initialize");
    cutlass_ok(gemm.run(st, nullptr, g.pdl), "run");
  }
};

}  // namespace bme

#define BME_KERNEL(id, traits, two)                       \
  static const bme::Kernel<traits, two> id##_impl(#id);   \
  static bme::Register id##_reg(&id##_impl);
