// Output stages that do the next step of the block straight from the accumulators, instead of storing the product for another
// kernel to read back.
//
// GluOp (up/gate multiply): SwiGLU and NVFP4 quantization. Without it the multiply writes [rows, 2I] BF16 and a second kernel reads that back to write [rows, I] NVFP4, 7 times fewer
// bytes. The weight rows must be interleaved, 16 gate rows then 16 up rows, so the 32 accumulators a thread sees at a time
// hold exactly one NVFP4 block of the result. Global scales are chosen before the multiply (GluScales in quantize.h).
//
// SumOp (down multiply): adds each row, times its weight, to its token's output with atomic BF16 adds. The output must be zero
// before. Additions round to BF16 one by one and arrive in any order, so the last bits can differ from run to run.
#pragma once
#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/fast_math.h"
#include "nvfp4.cuh"

namespace bme {

template <class Op>
Op op_base(cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<Op> const&);

template <class Base>
class RowOp : public Base {
 public:
  struct Extra {
    const float* alpha = nullptr;    // [E]
    const int* off = nullptr;        // [E + 1] first row of each expert
    const int* pad_off = nullptr;    // [E + 1] same, padded to 128 rows, for the scales
    const float* row_in = nullptr;   // [rows] multiplies the row: undoes its global scale (sum: and applies the routing weight)
    const float* row_out = nullptr;  // [rows] global scale of the output row
    uint8_t* sf = nullptr;
    const int* token = nullptr;      // sum only: [rows] the output row each row is added to
    uint32_t* sum = nullptr;         // sum only: [tokens, N] BF16
  };
  struct Arguments : Base::Arguments { Extra x{}; };
  struct Params : Base::Params { Extra x{}; };

  CUTLASS_DEVICE RowOp(Params const& p, typename Base::SharedStorage& s) : Base(p, s), x(p.x) {}

  template <class PS>
  static constexpr Params to_underlying_arguments(PS const& ps, Arguments const& a, void* ws) {
    Params p{};
    static_cast<typename Base::Params&>(p) = Base::to_underlying_arguments(ps, a, ws);
    p.x = a.x;
    return p;
  }

 protected:
  Extra const& x;
};

template <class Base>
class GluOp : public RowOp<Base> {
 public:
  using RowOp<Base>::RowOp;
  using RowOp<Base>::x;

  template <bool ReuseTmem = false, class LP, class LS, class AP, class AS, class PS, class Tile, class Coord, class AE, class AL>
  CUTLASS_DEVICE auto operator()(LP, LS load_state, AP acc_pipe, AS acc_state, PS problem, Tile tile, Coord coord,
                                 cute::Tensor<AE, AL> accumulators, typename Base::SharedStorage&) {
    using namespace cute;
    using Sub = Shape<_128, _64>;
    // Two 256-wide accumulators do not fit, so CUTLASS overlaps the last columns of one with the first of the next. Those must
    // be read first, and then the pipeline is released: buffer 0 is read right to left.
    static_assert(!ReuseTmem || CUTE_STATIC_V(size<1>(typename Base::EpilogueTile{})) <= 64, "one load covers the overlap");
    const bool back = ReuseTmem && acc_state.phase() == 0;
    auto [M, N, K, L] = problem;
    auto [mc, nc, kc, l] = coord;
    acc_pipe.consumer_wait(acc_state);

    Tensor tAcc = accumulators(make_coord(_, _), _0{}, _0{});
    Tensor tSub = flat_divide(tAcc, Sub{});  // (128, 64, 1, TileN / 64)
    auto t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b64x{}, tSub(_, _, _0{}, _0{}));
    auto thr = t2r.get_slice(threadIdx.x % 128);
    Tensor src = thr.partition_S(tSub);
    constexpr int kSubs = CUTE_STATIC_V(size<4>(src));
    static_assert(CUTE_STATIC_V(size<3>(src)) == 1 && kSubs % 2 == 0, "one row of tiles, and whole 32-byte stores");

    // where this thread's first accumulator sits in the expert's output
    Tensor ids = make_identity_tensor(make_shape(M, N));
    Tensor mine = thr.partition_D(flat_divide(local_tile(ids, take<0, 2>(tile), make_coord(mc, nc)), Sub{}));
    const int row = get<0>(mine(_0{})), col = get<1>(mine(_0{}));
    const int I = N / 2, S = I / 16, r = x.off[l] + row;
    const bool live = row < M;
    // silu(a G) (a U) = a^2 / 2 * G U (1 + tanh(a G / 2)): one slow instruction per value instead of an exp and a division
    const float half = live ? 0.5f * x.alpha[l] * x.row_in[r] : 0.f, by = live ? 2.f * half * half * x.row_out[r] : 0.f;
    uint8_t* const q = reinterpret_cast<uint8_t*>(this->params.ptr_D[l]) + long(row) * (I / 2);
    const ScaleRow sf(x.sf, live ? x.pad_off[l] + row : 0, S);

#pragma unroll 1  // short code: with a cold cache, fetching instructions takes longer than running them
    for (int i = 0; i < kSubs; i += 2) {
      uint2 w[2][2];
      uint32_t codes[2] = {};
#pragma unroll
      for (int j = 0; j < 2; ++j) {  // two loads of 64 accumulators, 32 output values each
        Tensor t = src(_, _, _, _0{}, back ? kSubs - 1 - (i + j) : i + j);
        Tensor acc = make_tensor<float>(shape(mine(_, _, _, _0{}, _0{})));
        copy(t2r, t, acc);
        if (i + j == (ReuseTmem ? 0 : kSubs - 1)) {
          cutlass::arch::fence_view_async_tmem_load();
          acc_pipe.consumer_release(acc_state);
          ++acc_state;
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          float v[16];
#pragma unroll
          for (int n = 0; n < 16; ++n) {
            const float gate = acc(32 * b + n), p = gate * acc(32 * b + 16 + n);
            v[n] = fmaf(p, cutlass::fast_tanh(gate * half), p);
          }
          uint32_t c;
          w[j][b] = encode16(v, c, by);
          codes[j] |= c << (8 * b);
        }
      }
      const int h = col / 2 + 32 * (back ? kSubs - 2 - i : i);  // first output value; I is a multiple of 64
      if (live && h < I) {
        const uint2 w0 = back ? w[1][0] : w[0][0], w1 = back ? w[1][1] : w[0][1];
        const uint2 w2 = back ? w[0][0] : w[1][0], w3 = back ? w[0][1] : w[1][1];
        SM100_STORE_256bit_CACHE_NOALLOCATION::copy(w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y,
                                                    *reinterpret_cast<uint256_t*>(q + h / 2));
        *reinterpret_cast<uint32_t*>(&sf[h / 16]) = back ? codes[1] | codes[0] << 16 : codes[0] | codes[1] << 16;
      }
    }
    return cute::make_tuple(acc_state, load_state);
  }
};

// Two values -> packed BF16, the first in the low half.
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
  uint32_t r = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
#endif
  return r;
}
__device__ __forceinline__ void add8(uint32_t* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
#endif
}

template <class Base>
class SumOp : public RowOp<Base> {
 public:
  using RowOp<Base>::RowOp;
  using RowOp<Base>::x;

  template <bool ReuseTmem = false, class LP, class LS, class AP, class AS, class PS, class Tile, class Coord, class AE, class AL>
  CUTLASS_DEVICE auto operator()(LP, LS load_state, AP acc_pipe, AS acc_state, PS problem, Tile tile, Coord coord,
                                 cute::Tensor<AE, AL> accumulators, typename Base::SharedStorage&) {
    using namespace cute;
    using Sub = Shape<_128, _64>;
    static_assert(!ReuseTmem || CUTE_STATIC_V(size<1>(typename Base::EpilogueTile{})) <= 64, "one load covers the overlap");
    const bool back = ReuseTmem && acc_state.phase() == 0;  // see GluOp
    auto [M, N, K, L] = problem;
    auto [mc, nc, kc, l] = coord;
    acc_pipe.consumer_wait(acc_state);

    Tensor tSub = flat_divide(accumulators(make_coord(_, _), _0{}, _0{}), Sub{});  // (128, 64, 1, TileN / 64)
    auto t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b64x{}, tSub(_, _, _0{}, _0{}));
    auto thr = t2r.get_slice(threadIdx.x % 128);
    Tensor src = thr.partition_S(tSub);
    constexpr int kSubs = CUTE_STATIC_V(size<4>(src));
    Tensor ids = make_identity_tensor(make_shape(M, N));
    Tensor mine = thr.partition_D(flat_divide(local_tile(ids, take<0, 2>(tile), make_coord(mc, nc)), Sub{}));
    const int row = get<0>(mine(_0{})), col = get<1>(mine(_0{})), r = x.off[l] + row;
    const bool live = row < M;
    const float by = live ? x.alpha[l] * x.row_in[r] : 0.f;
    uint32_t* const y = x.sum + (live ? long(x.token[r]) * (N / 2) : 0);

#pragma unroll 1
    for (int i = 0; i < kSubs; ++i) {
      const int sub = back ? kSubs - 1 - i : i;
      Tensor t = src(_, _, _, _0{}, sub);
      Tensor acc = make_tensor<float>(shape(mine(_, _, _, _0{}, _0{})));
      copy(t2r, t, acc);
      if (i == (ReuseTmem ? 0 : kSubs - 1)) {
        cutlass::arch::fence_view_async_tmem_load();
        acc_pipe.consumer_release(acc_state);
        ++acc_state;
      }
      const int c = col + 64 * sub;
#pragma unroll
      for (int b = 0; b < 64; b += 8) {
        if (!live || c + b >= N) continue;  // N is a multiple of 16
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = bf16x2(acc(b + 2 * j) * by, acc(b + 2 * j + 1) * by);
        add8(y + (c + b) / 2, w[0], w[1], w[2], w[3]);
      }
    }
    return cute::make_tuple(acc_state, load_state);
  }
};

template <class Epi, template <class> class Op>
struct RowEpilogue
    : cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<Op<decltype(op_base(std::declval<Epi>()))>> {
  using Up = cutlass::epilogue::collective::detail::Sm100TmaWarpSpecializedAdapter<Op<decltype(op_base(std::declval<Epi>()))>>;
  using Up::Up;
};

}  // namespace bme
