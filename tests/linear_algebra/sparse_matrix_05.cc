//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2024 - 2026 by the ryujin authors
//

#include "sparsity_pattern_helpers.h"

/*
 * Test distribute_local_to_global() on a mesh with hanging nodes.
 */

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  dealii::parallel::distributed::Triangulation<2> triangulation(MPI_COMM_WORLD);
  dealii::DoFHandler<2> dof_handler;
  dealii::AffineConstraints<double> affine_constraints;
  ryujin::DynamicSparsityPattern dsp;
  const auto partitioner =
      setup_hanging_nodes(triangulation, dof_handler, affine_constraints, dsp)
          .second;

  constexpr auto simd_width = dealii::VectorizedArray<double>::size();
  ryujin::SparsityPattern<simd_width> sparsity_pattern(0, dsp, partitioner);

  ryujin::SparseMatrix<double, 1, simd_width> sparse_matrix;
  sparse_matrix.reinit(sparsity_pattern);
  const auto view = sparse_matrix.view();

  /* Add a local contribution from all owning cells: */

  const auto rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  const unsigned int dofs_per_cell = dof_handler.get_fe().n_dofs_per_cell();
  std::vector<dealii::types::global_dof_index> dof_indices(dofs_per_cell);
  dealii::FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);

  for (unsigned int i = 0; i < dofs_per_cell; ++i)
    for (unsigned int j = 0; j < dofs_per_cell; ++j)
      cell_matrix(i, j) = (i == j ? 1. : -1.) * std::pow(10., rank);

  for (const auto &cell : dof_handler.active_cell_iterators()) {
    if (!cell->is_locally_owned())
      continue;

    cell->get_dof_indices(dof_indices);
    ryujin::distribute_local_to_global(
        cell_matrix, dof_indices, affine_constraints, *partitioner, view);
  }

  view.compress(dealii::VectorOperation::add);

  print_sparse_matrix(*partitioner, sparsity_pattern, sparse_matrix);
}
