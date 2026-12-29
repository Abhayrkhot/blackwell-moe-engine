// NVFP4 encoding, shared by the quantizer kernels and the fused GEMM output stage.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace bme {
namespace {

// Adding 2^23 leaves an integer, rounded to nearest even, in the low mantissa bits. Cheaper than float-to-int.
constexpr float kInt = 8388608.f;

// Round to nearest even; clamped to [2^-9, 448] so a scale is never zero, inf or nan.
__device__ uint32_t enc_ue4m3(float v) {
  if (!(v > 0.001953125f)) return 1;
  if (v >= 448.f) return 0x7E;
  if (v < 0.015625f) return __float_as_uint(fmaf(v, 512.f, kInt)) & 15;  // subnormal; 8 is the first normal
  const uint32_t u = __float_as_uint(v);
  return ((u + 0x7ffffu + ((u >> 20) & 1u)) >> 20) - (120u << 3);  // keep 3 mantissa bits, rebias 127 to 7
}
__device__ float dec_ue4m3(uint32_t c) {
  return c >= 8 ? __uint_as_float((c << 20) + (120u << 23)) : c * 0.001953125f;
}
// Codes 0..7 are 0, .5, 1, 1.5, 2, 3, 4, 6: steps of .5 up to 2, of 1 up to 4, then of 2. Saturates; nan -> 7.
__device__ uint32_t enc_e2m1(float v) {
  const float a = fminf(fabsf(v), 6.f);
  const float mul = a <= 2.f ? 2.f : a <= 4.f ? 1.f : .5f, off = a <= 2.f ? kInt : a <= 4.f ? kInt + 2.f : kInt + 4.f;
  return (__float_as_uint(fmaf(a, mul, off)) & 7u) | ((__float_as_uint(v) >> 28) & 8u);
}
// 8 values -> 8 codes, the first in the low bits. Blackwell converts two at a time and merges the bytes for free, if the
// merge is written exactly like this (the form CUTLASS found the compiler to recognize).
__device__ uint32_t enc8(const float* v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t bits;
  asm volatile(
      "{\n.reg .b8 b0;\n.reg .b8 b1;\n.reg .b8 b2;\n.reg .b8 b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n}"
      : "=r"(bits)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return bits;
#else
  uint32_t w = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) w |= enc_e2m1(v[j]) << (4 * j);
  return w;
#endif
}
// 16 values times `by` -> 16 codes and their scale code.
__device__ uint2 encode16(const float* v, uint32_t& scale, float by = 1.f) {
  float m = 0.f, s[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
  scale = enc_ue4m3(m * by / 6.f);
  const float d = by / dec_ue4m3(scale);
#pragma unroll
  for (int j = 0; j < 16; ++j) s[j] = v[j] * d;
  return {enc8(s), enc8(s + 8)};
}
// Scales live in tiles of 128 padded rows x 4 scales, 512 bytes each; the K tiles of 128 rows are contiguous. Offset of
// row t's scales in a tile. CUTLASS writes this layout differently for SM100 and SM103, but the offsets are the same.
__device__ __forceinline__ int tile_row(int t) { return (t & 31) * 16 + (t >> 5) * 4; }
__device__ float swiglu(float gate, float up) { return __fdividef(gate, 1.f + __expf(-gate)) * up; }


// Where row r's scale s lives, given the padded row that holds r's scales.
struct ScaleRow {
  uint8_t* p;
  __device__ ScaleRow(uint8_t* sf, int pr, int S) {
    p = sf + long(pr >> 7) * (S / 4) * 512 + tile_row(pr & 127);
  }
  __device__ uint8_t& operator[](int s) const { return p[long(s >> 2) * 512 + (s & 3)]; }
};

}  // namespace
}  // namespace bme
