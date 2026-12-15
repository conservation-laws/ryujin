//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "sparsity_pattern_helpers.h"

/*
 * Test SparseMatrix::compress(VectorOperation::add) on a mesh with hanging
 * nodes and a sparsity pattern without symmetrized ghost range.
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
      0, dsp, partitioner, /*symmetrize ghost range*/ false);

  print_sparsity(dsp, locally_relevant, *partitioner, sparsity_pattern);

  /* Fill every entry with 10^rank and add up the ghost rows: */

  ryujin::SparseMatrix<double, 1, simd_width> sparse_matrix;
  sparse_matrix.reinit(sparsity_pattern);
  const auto view = sparse_matrix.view();

  const auto rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  const auto pattern_view = sparsity_pattern.view();
  for (unsigned int i = 0; i < pattern_view.n_rows(); ++i)
    for (unsigned int k = 0; k < pattern_view.row_length(i); ++k)
      view.write_entry(std::pow(10., rank), i, k);

  view.compress(dealii::VectorOperation::add);

  print_sparse_matrix(*partitioner, sparsity_pattern, sparse_matrix);
}
