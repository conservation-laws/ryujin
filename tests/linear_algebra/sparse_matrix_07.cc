//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "sparsity_pattern_helpers.h"

#include <vector>

/*
 * Test SparseMatrix::update_ghost_rows(): populate the locally owned rows,
 * exchange the ghost rows on the host and on the default memory space, and
 * compare the results.
 */

using HostSpace = dealii::MemorySpace::Host;
using DefaultSpace = dealii::MemorySpace::Default;

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  dealii::parallel::distributed::Triangulation<2> triangulation(MPI_COMM_WORLD);
  dealii::GridGenerator::hyper_cube(triangulation);
  triangulation.refine_global(2);

  dealii::DoFHandler<2> dof_handler(triangulation);
  dof_handler.distribute_dofs(dealii::FE_Q<2>(1));

  const auto &locally_owned = dof_handler.locally_owned_dofs();
  const auto locally_relevant =
      dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);

  dealii::AffineConstraints<double> affine_constraints;
  affine_constraints.reinit(locally_owned, locally_relevant);
  affine_constraints.close();

  ryujin::DynamicSparsityPattern dsp;
  dsp.reinit(locally_relevant);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      ryujin::DoFTools::add_cell_couplings(cell, affine_constraints, dsp);
  dsp.compress();
  dsp.distribute(locally_owned, MPI_COMM_WORLD);

  const auto partitioner = std::make_shared<Partitioner>(
      locally_owned, locally_relevant, MPI_COMM_WORLD);

  /* The sparsity pattern has to be accessible on both memory spaces: */

  constexpr auto simd_width = dealii::VectorizedArray<double>::size();
  ryujin::SparsityPattern<simd_width> sparsity_pattern(
      0,
      dsp,
      partitioner,
      /*symmetrize ghost range*/ true,
      ryujin::TransferPolicy::implicit_transfers);
  const auto pattern_view = sparsity_pattern.view();

  ryujin::SparseMatrix<double, 1, simd_width> sparse_matrix;
  sparse_matrix.reinit(sparsity_pattern);

  const unsigned int n_locally_owned = partitioner->locally_owned_size();

  /* Populate the locally owned rows with 1000 * row + column: */

  {
    const auto view = sparse_matrix.view();
    for (unsigned int i = 0; i < n_locally_owned; ++i) {
      const auto i_global = partitioner->local_to_global(i);
      const unsigned int *js = pattern_view.columns(i);
      for (unsigned int k = 0; k < pattern_view.row_length(i); ++k)
        view.write_entry(
            1000. * i_global + partitioner->local_to_global(js[k]), i, k);
    }
  }

  const auto read_ghost_rows = [&]() {
    std::vector<double> result;
    const auto view = std::as_const(sparse_matrix).view<HostSpace>();
    for (unsigned int i = n_locally_owned; i < pattern_view.n_rows(); ++i)
      for (unsigned int k = 0; k < pattern_view.row_length(i); ++k)
        result.push_back(view.read_entry(i, k));
    return result;
  };

  /* Exchange ghost rows on the host memory space: */

  sparse_matrix.view<HostSpace>().update_ghost_rows();
  const auto host_result = read_ghost_rows();

  /* Exchange ghost rows on the default memory space: */

  sparse_matrix.view<HostSpace>().zero_out_ghost_rows();
  sparse_matrix.move_to_memory_space<DefaultSpace>();
  sparse_matrix.view<DefaultSpace>().update_ghost_rows();
  sparse_matrix.move_to_memory_space<HostSpace>();
  const auto default_result = read_ghost_rows();

  print_rank_by_rank("\n\nGhost rows after update_ghost_rows():\n", [&]() {
    for (std::size_t k = 0; k < host_result.size(); ++k)
      std::cout << host_result[k] << " " << default_result[k]
                << (host_result[k] == default_result[k] ? " ok" : " MISMATCH")
                << std::endl;
  });
}
