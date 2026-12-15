//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2024 - 2026 by the ryujin authors
//

#pragma once

#include <ryujin/discretization/local_index_handling.h>
#include <ryujin/linear_algebra/sparse_matrix.h>
#include <ryujin/linear_algebra/sparsity_pattern.h>

#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/grid/grid_generator.h>

#include <chrono>
#include <iostream>
#include <thread>

using Partitioner = dealii::Utilities::MPI::Partitioner;

/*
 * Print the title on rank 0 and then call print() rank by rank.
 */
template <typename Callable>
void print_rank_by_rank(const std::string &title, const Callable &print)
{
  const auto rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  const auto n_ranks = dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);

  for (unsigned int i = 0; i < n_ranks; ++i) {
    if (i == rank) {
      if (rank == 0)
        std::cout << title;
      std::cout << "Rank " << rank << std::endl;
      print();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    MPI_Barrier(MPI_COMM_WORLD);
  }
}

/*
 * Distribute Q1 DoFs on a unit square with 4 hanging nodes, and set up
 * hanging node constraints and the sparsity pattern. Returns the locally
 * relevant set enlarged by all couplings, and the matching partitioner.
 */
inline auto
setup_hanging_nodes(dealii::parallel::distributed::Triangulation<2> &tria,
                    dealii::DoFHandler<2> &dof_handler,
                    dealii::AffineConstraints<double> &affine_constraints,
                    ryujin::DynamicSparsityPattern &dsp)
{
  /* Refine twice globally and the bottom left quadrant once more: */
  dealii::GridGenerator::hyper_cube(tria);
  tria.refine_global(1);
  tria.begin_active()->set_refine_flag();
  tria.execute_coarsening_and_refinement();
  tria.refine_global(1);

  dof_handler.reinit(tria);
  dof_handler.distribute_dofs(dealii::FE_Q<2>(1));

  const auto &locally_owned = dof_handler.locally_owned_dofs();
  auto locally_relevant =
      dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);

  affine_constraints.reinit(locally_owned, locally_relevant);
  dealii::DoFTools::make_hanging_node_constraints(dof_handler,
                                                  affine_constraints);
  affine_constraints.close();

  if (!affine_constraints.is_consistent_in_parallel(
          dealii::Utilities::MPI::all_gather(MPI_COMM_WORLD, locally_owned),
          locally_relevant,
          MPI_COMM_WORLD,
          true)) {
    std::cout << "Oh Nooo!" << std::endl;
    __builtin_trap();
  }

  dsp.reinit(locally_relevant);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      ryujin::DoFTools::add_cell_couplings(cell, affine_constraints, dsp);
  dsp.compress();
  dsp.distribute(locally_owned, MPI_COMM_WORLD);

  for (const auto row : dsp.row_index_set())
    for (const auto column : dsp.columns(row))
      locally_relevant.add_index(column);
  locally_relevant.compress();

  return std::pair(locally_relevant,
                   std::make_shared<const Partitioner>(
                       locally_owned, locally_relevant, MPI_COMM_WORLD));
}

/*
 * Print the preliminary sparsity pattern, the index sets, the final
 * sparsity pattern, and its exchange pattern.
 */
template <int simd_width>
void print_sparsity(const ryujin::DynamicSparsityPattern &dsp,
                    const dealii::IndexSet &locally_relevant,
                    const Partitioner &partitioner,
                    const ryujin::SparsityPattern<simd_width> &sparsity_pattern)
{
  print_rank_by_rank("\nPreliminary sparsity pattern (global numbering):\n",
                     [&]() { dsp.print(std::cout); });

  print_rank_by_rank("\nIndex sets (owned and extended relevant):\n", [&]() {
    partitioner.locally_owned_range().print(std::cout);
    locally_relevant.print(std::cout);
  });

  print_rank_by_rank(
      "\nModified sparsity pattern (global numbering):\n", [&]() {
        const auto view = sparsity_pattern.view();
        for (unsigned int i = 0; i < view.n_rows(); ++i) {
          const unsigned int *js = view.columns(i);
          std::cout << "[" << partitioner.local_to_global(i);
          for (unsigned int k = 0; k < view.row_length(i); ++k)
            std::cout << "," << partitioner.local_to_global(js[k]);
          std::cout << "]" << std::endl;
        }
      });

  print_rank_by_rank("\nExchange pattern:\n", [&]() {
    std::cout << "Receive targets:\n";
    for (const auto &[left, right] : sparsity_pattern.receive_targets())
      std::cout << left << " : " << right << "\n";

    std::cout << "Send targets:\n";
    for (const auto &[left, right] : sparsity_pattern.send_targets())
      std::cout << left << " : " << right << "\n";

    std::cout << "Entries to be sent:\n";
    const auto &entries = sparsity_pattern.entries_to_be_sent();
    for (std::size_t c = 0; c < entries.size(); ++c)
      std::cout << entries.view()[c].row << " : "
                << entries.view()[c].column_index << "\n";
    std::cout << std::endl;
  });
}

/*
 * Print all entries of a sparse matrix in global numbering.
 */
template <int simd_width>
void print_sparse_matrix(
    const Partitioner &partitioner,
    const ryujin::SparsityPattern<simd_width> &sparsity_pattern,
    const ryujin::SparseMatrix<double, 1, simd_width> &sparse_matrix)
{
  print_rank_by_rank("\n\nSparse matrix contents:\n", [&]() {
    const auto pattern = sparsity_pattern.view();
    const auto matrix = sparse_matrix.view();
    for (unsigned int i = 0; i < pattern.n_rows(); ++i) {
      const unsigned int *js = pattern.columns(i);
      for (unsigned int k = 0; k < pattern.row_length(i); ++k)
        std::cout << "(" << partitioner.local_to_global(i) << ","
                  << partitioner.local_to_global(js[k]) << ") "
                  << matrix.read_entry(i, k) << std::endl;
    }
  });
}
