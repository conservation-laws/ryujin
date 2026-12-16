//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/base/loop.h>
#include <ryujin/linear_algebra/sparse_matrix.h>

/*
 * Test explicit transfers of SparseMatrix: copy_to_memory_space() keeps both
 * memory spaces resident, move_to_memory_space() deallocates the moved-from
 * memory space.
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
  sparsity_pattern.copy_to_memory_space<dealii::MemorySpace::Default>();

  ryujin::SparseMatrix<double, 1, simd_width> sparse_matrix;
  sparse_matrix.reinit(sparsity_pattern);

  using HostSpace = dealii::MemorySpace::Host;
  using DefaultSpace = dealii::MemorySpace::Default;

  const auto print_status = [&]() {
    std::cout << "HostSpace resident == "
              << sparse_matrix.is_resident<HostSpace>() << std::endl
              << "DefaultSpace resident == "
              << sparse_matrix.is_resident<DefaultSpace>() << std::endl;
  };

  /* Fill entries on the host space: */

  print_status();
  {
    const auto host_view = sparse_matrix.view();
    host_view.write_entry(22.0, 0, 1);
    host_view.write_entry(20.0, 0, 2);
    host_view.write_entry(220.0, 1, 1);
    host_view.write_entry(200.0, 1, 2);
    host_view.write_entry(2200.0, 2, 1);
    host_view.write_entry(2000.0, 2, 2);
  }

  /* Copying to the default space keeps both spaces resident: */

  std::cout << "After copy to DefaultSpace:" << std::endl;
  sparse_matrix.copy_to_memory_space<DefaultSpace>();
  print_status();
  std::cout << "After repeated copy to DefaultSpace:" << std::endl;
  sparse_matrix.copy_to_memory_space<DefaultSpace>();
  print_status();

  /* A writable host access with both spaces resident invalidates nothing: */

  {
    auto view = sparse_matrix.view<HostSpace>();
    view.write_entry(4.0, 0, 1);
  }
  std::cout << "After writable host access:" << std::endl;
  print_status();

  /* Moving to the host does not copy back: the host write must survive. */

  std::cout << "After move to HostSpace:" << std::endl;
  sparse_matrix.move_to_memory_space<HostSpace>();
  print_status();
  std::cout << "Entry (0, 1): " << sparse_matrix.view().read_entry(0, 1)
            << std::endl;

  /* Sum up rows on the default space: */

  std::cout << "After move to DefaultSpace:" << std::endl;
  sparse_matrix.move_to_memory_space<DefaultSpace>();
  print_status();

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

  /* Copying back to the host keeps the device data resident: */

  std::cout << "After copy to HostSpace:" << std::endl;
  sparse_matrix.copy_to_memory_space<HostSpace>();
  print_status();

  /* Read the data back through a read only host view: */

  const auto host_view = std::as_const(sparse_matrix).view<HostSpace>();
  std::cout << "Entry (0, 0): " << host_view.read_entry(0, 0) << std::endl;
  std::cout << "Entry (1, 0): " << host_view.read_entry(1, 0) << std::endl;
  std::cout << "Entry (2, 0): " << host_view.read_entry(2, 0) << std::endl;
}
