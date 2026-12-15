//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/base/loop.h>
#include <ryujin/linear_algebra/sparse_matrix.h>
#include <ryujin/linear_algebra/sparsity_pattern.h>

/*
 * Test the memory space residency of SparsityPattern: it is resident on
 * both memory spaces after reinit(), and a SparseMatrixView requires the
 * pattern to be resident on its memory space.
 */

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  constexpr auto simd_width = dealii::VectorizedArray<double>::size();

  /* Create sparsity pattern: */

  ryujin::DynamicSparsityPattern dsp;
  dsp.reinit(dealii::complete_index_set(3));
  for (unsigned int i = 0; i < 3; ++i)
    for (unsigned int j = 0; j < 3; ++j)
      dsp.add(i, j);
  dsp.compress();

  const auto partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(3);

  ryujin::SparsityPattern<simd_width> sparsity_pattern(0, dsp, partitioner);

  using HostSpace = dealii::MemorySpace::Host;
  using DefaultSpace = dealii::MemorySpace::Default;

  const auto print_status = [&]() {
    std::cout << "HostSpace resident == "
              << sparsity_pattern.is_resident<HostSpace>() << std::endl
              << "DefaultSpace resident == "
              << sparsity_pattern.is_resident<DefaultSpace>() << std::endl;
  };

  /* After reinit the pattern is resident on both memory spaces: */

  print_status();

  /* Moving to the host deallocates the device mirror: */

  std::cout << "After move to HostSpace:" << std::endl;
  sparsity_pattern.move_to_memory_space<HostSpace>();
  print_status();

  /* Set up a sparse matrix on the (host resident) pattern: */

  ryujin::SparseMatrix<double, 1, simd_width> sparse_matrix;
  sparse_matrix.reinit(sparsity_pattern);

  {
    const auto host_view = sparse_matrix.view();
    host_view.write_entry(22.0, 0, 1);
    host_view.write_entry(20.0, 0, 2);
    host_view.write_entry(220.0, 1, 1);
    host_view.write_entry(200.0, 1, 2);
    host_view.write_entry(2200.0, 2, 1);
    host_view.write_entry(2000.0, 2, 2);
  }

  /* A device view of the matrix requires a device resident pattern: */

  std::cout << "After copy to DefaultSpace:" << std::endl;
  sparsity_pattern.copy_to_memory_space<DefaultSpace>();
  print_status();

  /* Sum up rows on the default space: */

  sparse_matrix.move_to_memory_space<DefaultSpace>();

  const auto &view = sparse_matrix.template view<DefaultSpace>();
  ryujin::loop<DefaultSpace, double>(
      "test",
      [=](auto, const unsigned int i) {
        const auto a = view.read_entry(i, 1);
        const auto b = view.read_entry(i, 2);
        view.write_entry(a + b, i, 0);
      },
      0,
      0,
      3);

  /* Read entries on the host space: */

  sparse_matrix.move_to_memory_space<HostSpace>();

  const auto host_view = sparse_matrix.view();
  std::cout << "Entry (0, 0): " << host_view.read_entry(0, 0) << std::endl;
  std::cout << "Entry (1, 0): " << host_view.read_entry(1, 0) << std::endl;
  std::cout << "Entry (2, 0): " << host_view.read_entry(2, 0) << std::endl;
}
