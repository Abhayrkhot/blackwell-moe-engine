// Kernels with one planted bug each. bench/sanitize.py runs them first: a tool that misses these cannot clear the others.
#include <cuda_runtime.h>
#include "quantize.h"

namespace {
__global__ void overrun(char* p, long n) { p[n + threadIdx.x] = 1; }
__global__ void race(int* out) {
  extern __shared__ volatile int s[];
  s[0] = threadIdx.x;  // every thread writes the same word, and reads it with no barrier in between
  out[threadIdx.x] = s[0];
}
__global__ void bad_mask(int* out) {
  __syncwarp(0x0000ffffu);  // lanes 16 to 31 call it too, but are not in the mask
  out[threadIdx.x] = 1;
}
}  // namespace

void bme::broken(int kind, void* p, long bytes, cudaStream_t st) {
  if (kind == 0) overrun<<<1, 64, 0, st>>>((char*)p, bytes);
  if (kind == 1) race<<<1, 64, 16, st>>>((int*)p);
  if (kind == 2) bad_mask<<<1, 64, 0, st>>>((int*)p);
}
