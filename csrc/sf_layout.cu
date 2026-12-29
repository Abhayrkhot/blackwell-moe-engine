// CUTLASS's SM103 scale layout, evaluated on the host so tests can compare ours with it.
#include "cute/tensor.hpp"
#include "cutlass/detail/sm103_blockscaled_layout.hpp"
#include "quantize.h"

long bme::sf_offset(int rows, int K, int row, int s) {
  auto l = cutlass::detail::Sm103BlockScaledConfig<16>::tile_atom_to_shape_SFA(cute::make_shape(rows, 0, K, 1));
  return long(l(row, s * 16, 0));
}
