// Token exchange for expert parallelism with plain kernels: every GPU stores straight into the memory of the others. A token travels
// only to the GPUs that own one of its experts. Rows keep their place (token t is always row t), so no counts have to be agreed on
// and the host is never asked anything.
#include "exchange.h"
#include <cstdint>
#include "pdl.h"
#include "quantize.h"

namespace bme {
namespace {

__device__ uint32_t needs(const int* ids, const int* owner, int k, int E) {
  uint32_t m = 0;
  for (int j = 0; j < k; ++j) m |= 1u << owner[clamp_id(ids[j], E, -1)];
  return m;
}
__device__ void copy_row(const void* from, void* to, int H) {
  for (int c = threadIdx.x; c < H / 8; c += blockDim.x) static_cast<uint4*>(to)[c] = static_cast<const uint4*>(from)[c];
}
__device__ __forceinline__ const char* row(const void* p, long t, int H) { return static_cast<const char*>(p) + t * H * 2; }
__device__ __forceinline__ char* row(void* p, long t, int H) { return static_cast<char*>(p) + t * H * 2; }

__global__ void push_tokens_kernel(const void* x, const int* ids, const float* w, const int* owner, Peers to, Peers route, long gap,
                                   int k, int H, int E) {
  const long t = blockIdx.x;
  for (int g = 0; g < kMaxPeers && threadIdx.x < k; ++g)
    if (int* r = static_cast<int*>(route.p[g])) {
      const long i = t * k + threadIdx.x;  // k is at most 32, a block has more threads
      r[i] = ids[i], r[gap + i] = __float_as_int(w[i]);
    }
  for (uint32_t m = needs(ids + t * k, owner, k, E); m; m &= m - 1)
    if (void* p = to.p[__ffs(m) - 1]) copy_row(row(x, t, H), row(p, t, H), H);
}

__device__ unsigned long long nanoseconds() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// The stores of earlier kernels on this GPU are done when this one starts. It announces that, then waits for the others' announcements.
__global__ void fence_kernel(Peers flags, int me, int n) {
  volatile int* const mine = static_cast<int*>(flags.p[me]);
  const int now = mine[me] + 1;
  __threadfence_system();
  for (int g = 0; g < n; ++g) static_cast<volatile int*>(flags.p[g])[me] = now;
  __threadfence_system();
  const unsigned long long start = nanoseconds(), limit = 60'000'000'000ull;
  for (int g = 0; g < n; ++g)
    while (mine[g] - now < 0)  // the difference survives a wrap-around
      if (nanoseconds() - start > limit) __trap();  // another GPU is gone: fail instead of hanging for ever
  __threadfence_system();
}

__global__ void push_sums_kernel(const void* y, const int* ids, const int* owner, Peers home, int me, int T, int k, int H, int E) {
  const long r = blockIdx.x;
  void* const p = home.p[r / T];
  if (p && needs(ids + r * k, owner, k, E) >> me & 1) copy_row(row(y, r, H), row(p, r % T, H), H);
}

__device__ uint32_t to_bf16(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__global__ void sum_kernel(Peers from, const int* ids, const int* owner, void* out, int k, int H, int E) {
  const long t = blockIdx.x;
  const uint32_t need = needs(ids + t * k, owner, k, E);
  for (int c = threadIdx.x; c < H / 8; c += blockDim.x) {
    float s[8] = {};
    for (uint32_t m = need; m; m &= m - 1) {
      const uint4 v = reinterpret_cast<const uint4*>(row(from.p[__ffs(m) - 1], t, H))[c];
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += __uint_as_float(w[j] << 16), s[2 * j + 1] += __uint_as_float(w[j] & 0xffff0000u);
    }
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) w[j] = to_bf16(s[2 * j]) | to_bf16(s[2 * j + 1]) << 16;
    reinterpret_cast<uint4*>(row(out, t, H))[c] = make_uint4(w[0], w[1], w[2], w[3]);
  }
}

int threads(int H) { return H >= 2048 ? 256 : (H / 8 + 31) / 32 * 32; }

}  // namespace

void push_tokens(const void* x, const int* ids, const float* w, const int* owner, Peers to, Peers route, long gap, int T, int k, int H, int E,
                 cudaStream_t st) {
  launch(push_tokens_kernel, T, threads(H), st, false, x, ids, w, owner, to, route, gap, k, H, E);
}
void fence(Peers flags, int me, int n, cudaStream_t st) { launch(fence_kernel, 1, 1, st, false, flags, me, n); }
void push_sums(const void* y, const int* ids, const int* owner, Peers home, int me, int n, int T, int k, int H, int E, cudaStream_t st) {
  launch(push_sums_kernel, n * T, threads(H), st, false, y, ids, owner, home, me, T, k, H, E);
}
void sum_shares(Peers from, const int* ids, const int* owner, void* out, int T, int k, int H, int E, cudaStream_t st) {
  launch(sum_kernel, T, threads(H), st, false, from, ids, owner, out, k, H, E);
}
}  // namespace bme
