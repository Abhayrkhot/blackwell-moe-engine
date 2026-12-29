#pragma once
#include <cuda_runtime.h>
namespace bme {
constexpr int kMaxPeers = 16;
// One [T, H] BF16 buffer per GPU of the group; null: none. Buffers of other GPUs are written over NVLink.
struct Peers {
  void* p[kMaxPeers] = {};
};
// owner[e]: the GPU that holds expert e. A token "needs" the GPUs that own one of its experts ids[t, 0..k).
// Token row t of x goes to row t of to.p[g], for every GPU g the token needs. Its ids and routing weights go to route.p[g] of every
// GPU: [2, T * k] ints each, `gap` ints apart.
void push_tokens(const void* x, const int* ids, const float* w, const int* owner, Peers to, Peers route, long gap, int T, int k, int H, int E,
                 cudaStream_t st);
// Waits, on the GPU, until every GPU of the group has reached its same call. What they stored here before is then visible to later
// kernels. flags.p[g]: [n] ints on GPU g, zero at the start; each GPU counts up its own entry on all of them.
void fence(Peers flags, int me, int n, cudaStream_t st);
// y [n * T, H] holds this GPU's partial sums for the tokens of all n GPUs. Each row that has one goes home: row g * T + t to row t of
// home.p[g].
void push_sums(const void* y, const int* ids, const int* owner, Peers home, int me, int n, int T, int k, int H, int E, cudaStream_t st);
// out[t] = sum of row t of from.p[g] over the GPUs g the token needs.
void sum_shares(Peers from, const int* ids, const int* owner, void* out, int T, int k, int H, int E, cudaStream_t st);
}  // namespace bme
