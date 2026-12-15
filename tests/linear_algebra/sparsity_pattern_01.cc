//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2024 - 2026 by the ryujin authors
//

#include "sparsity_pattern_helpers.h"

/*
 * Test SparsityPattern with symmetrized ghost range on a mesh with hanging
 * nodes: print the pattern and its exchange pattern.
 */

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  dealii::parallel::distributed::Triangulation<2> triangulation(MPI_COMM_WORLD);
  dealii::DoFHandler<2> dof_handler;
  dealii::AffineConstraints<double> affine_constraints;
  ryujin::DynamicSparsityPattern dsp;
  const auto [locally_relevant, partitioner] =
      setup_hanging_nodes(triangulation, dof_handler, affine_constraints, dsp);

  constexpr auto simd_width = dealii::VectorizedArray<double>::size();
  ryujin::SparsityPattern<simd_width> sparsity_pattern(
      0, dsp, partitioner, /*symmetrize ghost range*/ true);

  print_sparsity(dsp, locally_relevant, *partitioner, sparsity_pattern);
}
