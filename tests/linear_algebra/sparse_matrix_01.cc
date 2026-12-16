//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2020 - 2026 by the ryujin authors
//

#include <ryujin/linear_algebra/sparse_matrix.h>

/*
 * Test scalar and SIMD (transposed) read access of SparseMatrixView.
 */

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  using VA = dealii::VectorizedArray<double>;
  constexpr auto simd_width = VA::size();

  ryujin::DynamicSparsityPattern spars;
  spars.reinit(dealii::complete_index_set(14));
  spars.add(0, 0);
  spars.add(0, 1);
  spars.add(0, 13);
  for (unsigned int i = 1; i < 12; ++i) {
    spars.add(i, i - 1);
    spars.add(i, i);
    spars.add(i, i + 1);
  }
  spars.add(12, 12);
  spars.add(12, 11);
  spars.add(13, 13);
  spars.add(13, 0);
  spars.compress();

  const auto partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(14);

  constexpr unsigned int n_internal = (12 / simd_width) * simd_width;
  ryujin::SparsityPattern<simd_width> my_sparsity(
      n_internal, spars, partitioner);

  ryujin::SparseMatrix<double, 1, simd_width> my_sparse(my_sparsity);
  const auto my_sparsity_view = my_sparsity.view();
  const auto my_sparse_view = my_sparse.view();
  for (unsigned i = 0; i < 12; ++i)
    for (unsigned j = 0; j < 3; ++j)
      my_sparse_view.write_entry(static_cast<double>(i * 3 + j), i, j);
  my_sparse_view.write_entry(36., 12, 0);
  my_sparse_view.write_entry(37., 12, 1);
  my_sparse_view.write_entry(38., 13, 0);
  my_sparse_view.write_entry(39., 13, 1);
  std::cout << "Matrix entries row by row" << std::endl;
  for (unsigned int i = 0; i < my_sparsity_view.n_rows(); ++i) {
    for (unsigned int j = 0; j < my_sparsity_view.row_length(i); ++j)
      std::cout << my_sparse_view.read_entry(i, j) << " ";
    std::cout << std::endl;
  }
  std::cout << "Matrix entries by SIMD rows" << std::endl;
  for (unsigned int i = 0; i < n_internal; i += simd_width) {
    for (unsigned int j = 0; j < 3; ++j)
      std::cout << my_sparse_view.read_entry<VA>(i, j) << "   ";
    std::cout << std::endl;
  }
  for (unsigned int i = n_internal; i < 14; i++)
    std::cout << my_sparse_view.read_entry(i, 0) << " "
              << my_sparse_view.read_entry(i, 1) << " ";
  std::cout << std::endl;

  std::cout << "Matrix entries transposed row by row" << std::endl;
  for (unsigned int i = 0; i < my_sparsity_view.n_rows(); ++i) {
    for (unsigned int j = 0; j < my_sparsity_view.row_length(i); ++j)
      std::cout << my_sparse_view.read_transposed_entry(i, j) << " ";
    std::cout << std::endl;
  }

  std::cout << "Matrix entries transposed by SIMD row" << std::endl;
  for (unsigned int i = 0; i < n_internal; i += simd_width) {
    for (unsigned int j = 0; j < 3; ++j)
      std::cout << my_sparse_view.read_transposed_entry<VA>(i, j) << "   ";
    std::cout << std::endl;
  }
  for (unsigned int i = n_internal; i < 14; i++)
    std::cout << my_sparse_view.read_transposed_entry(i, 0) << " "
              << my_sparse_view.read_transposed_entry(i, 1) << " ";
  std::cout << std::endl;
}
