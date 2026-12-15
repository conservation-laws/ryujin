//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/linear_algebra/sparse_matrix.h>

/*
 * Test creation of SparseMatrixView from a mutable and a const SparseMatrix.
 */

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  constexpr auto simd_width = dealii::VectorizedArray<double>::size();

  /* Create sparsity pattern: */

  ryujin::DynamicSparsityPattern dsp;
  dsp.reinit(dealii::complete_index_set(1));
  dsp.add(0, 0);
  dsp.compress();

  const auto partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(1);

  ryujin::SparsityPattern<simd_width> sparsity_pattern(0, dsp, partitioner);

  ryujin::SparseMatrix<double, 1, simd_width> sparse_matrix;
  sparse_matrix.reinit(sparsity_pattern);

  auto view_1 = sparse_matrix.view();
  const auto view_2 = sparse_matrix.view();
  std::cout << view_1.read_entry(0, 0) << std::endl;
  std::cout << view_2.read_entry(0, 0) << std::endl;
  view_1.write_entry(0., 0, 0);
  view_2.write_entry(1., 0, 0);
  view_1.add_entry(2., 0, 0);
  view_2.add_entry(3., 0, 0);
  std::cout << view_1.read_entry(0, 0) << std::endl;
  std::cout << view_2.read_entry(0, 0) << std::endl;

  auto &sparse_matrix_ref_1 = sparse_matrix;
  auto view_3 = sparse_matrix_ref_1.view();
  const auto view_4 = sparse_matrix_ref_1.view();

  std::cout << view_3.read_entry(0, 0) << std::endl;
  std::cout << view_4.read_entry(0, 0) << std::endl;
  view_3.write_entry(10., 0, 0);
  view_4.write_entry(11., 0, 0);
  view_3.add_entry(2., 0, 0);
  view_4.add_entry(3., 0, 0);
  std::cout << view_3.read_entry(0, 0) << std::endl;
  std::cout << view_4.read_entry(0, 0) << std::endl;

  /* Views of a const matrix are read only: */

  const auto &sparse_matrix_ref_2 = sparse_matrix;
  auto view_5 = sparse_matrix_ref_2.view();
  const auto view_6 = sparse_matrix_ref_2.view();
  std::cout << view_5.read_entry(0, 0) << std::endl;
  std::cout << view_6.read_entry(0, 0) << std::endl;
}
