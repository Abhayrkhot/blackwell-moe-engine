#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
namespace bme {
// Launch a kernel, optionally overlapping its start with the end of the previous kernel on the stream (SM90 and
// later). The kernel must call wait_on_dependent_grids() before it reads anything.
template <class... P, class... A>
void launch_with(int shared_bytes, void (*kernel)(P...), int blocks, int threads, cudaStream_t st, bool pdl, A... args) {
  cudaLaunchConfig_t c{};
  c.dynamicSmemBytes = shared_bytes;
  c.gridDim = dim3(blocks);
  c.blockDim = dim3(threads);
  c.stream = st;
  cudaLaunchAttribute at{};
  at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at.val.programmaticStreamSerializationAllowed = 1;
  c.attrs = &at;
  c.numAttrs = pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&c, kernel, P(args)...);
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class... P, class... A>
void launch(void (*kernel)(P...), int blocks, int threads, cudaStream_t st, bool pdl, A... args) {
  launch_with(0, kernel, blocks, threads, st, pdl, args...);
}
}  // namespace bme
