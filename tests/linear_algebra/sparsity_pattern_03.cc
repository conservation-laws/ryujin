//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "sparsity_pattern_helpers.h"

#include <deal.II/fe/fe_dgq.h>

/*
 * Test a rectangular SparsityPattern and a SparseMatrix on top of it. The
 * pattern couples the degrees of freedom of a cG Q1 space with the
 * collocated degrees of freedom of the dG Q1 space on the same mesh. We
 * check the pattern of the locally owned rows, the exchange of ghost
 * rows, and vectorized access:
 *
 *  - cG rows and dG columns: the rows have a varying length and are stored
 *    in CSR format.
 *
 *  - dG rows and cG columns: every row has one entry and the locally
 *    owned rows are stored in the vectorized row index region.
 */

constexpr auto rectangular = ryujin::PatternShape::rectangular;
constexpr auto simd_width = dealii::VectorizedArray<double>::size();

template <typename View>
concept has_transposed_entry =
    requires(View view) { view.read_transposed_entry(0u, 0u); };

template <typename View>
concept has_transposed_offset =
    requires(View view) { view.transposed_offset(0u, 0u); };


void test(const std::string &title,
          const dealii::DoFHandler<2> &dof_handler_rows,
          const dealii::DoFHandler<2> &dof_handler_columns,
          const bool vectorize)
{
  using namespace dealii;
  using VA = VectorizedArray<double>;

  const auto make_partitioner = [](const auto &dof_handler) {
    return std::make_shared<const Partitioner>(
        dof_handler.locally_owned_dofs(),
        DoFTools::extract_locally_relevant_dofs(dof_handler),
        MPI_COMM_WORLD);
  };
  const auto row_partitioner = make_partitioner(dof_handler_rows);
  const auto column_partitioner = make_partitioner(dof_handler_columns);

  /*
   * Both elements enumerate their degrees of freedom lexicographically,
   * so that local degrees of freedom with the same index are collocated:
   */

  ryujin::DynamicSparsityPattern dsp;
  dsp.reinit(DoFTools::extract_locally_relevant_dofs(dof_handler_rows));

  std::vector<types::global_dof_index> rows(4);
  std::vector<types::global_dof_index> columns(4);
  for (const auto &cell : dof_handler_rows.active_cell_iterators()) {
    if (cell->is_artificial())
      continue;
    cell->get_dof_indices(rows);
    cell->as_dof_handler_iterator(dof_handler_columns)
        ->get_dof_indices(columns);
    for (unsigned int i = 0; i < 4; ++i)
      dsp.add(rows[i], columns[i]);
  }
  dsp.compress();

  const unsigned int n_internal =
      vectorize
          ? row_partitioner->locally_owned_size() / simd_width * simd_width
          : 0;

  ryujin::SparsityPattern<simd_width, rectangular> sparsity_pattern;
  sparsity_pattern.reinit(n_internal, dsp, row_partitioner, column_partitioner);

  ryujin::SparseMatrix<double, 1, simd_width, simd_width, rectangular>
      sparse_matrix(sparsity_pattern);

  const auto pattern = sparsity_pattern.view();
  const auto matrix = sparse_matrix.view();

  /* A rectangular matrix does not offer transposed access: */
  static_assert(!has_transposed_entry<decltype(matrix)>);
  static_assert(!has_transposed_offset<decltype(pattern)>);

  const unsigned int n_owned = pattern.n_locally_owned_dofs();
  const unsigned int n_rows = pattern.n_rows();

  const auto global_sum = [](const double value) {
    return Utilities::MPI::sum(value, MPI_COMM_WORLD);
  };
  const auto global_and = [](const bool value) {
    return Utilities::MPI::min(value ? 1 : 0, MPI_COMM_WORLD) == 1;
  };

  /* Every pair of collocated degrees of freedom has one owned entry: */

  double n_owned_entries = 0.;
  for (unsigned int i = 0; i < n_owned; ++i)
    n_owned_entries += pattern.row_length(i);

  const auto n_dofs_dg =
      std::max(dof_handler_rows.n_dofs(), dof_handler_columns.n_dofs());

  /* The value of an entry in terms of its global row and column index: */
  const auto value = [&](const unsigned int i, const unsigned int k) {
    const auto row = row_partitioner->local_to_global(i);
    const auto j = pattern.columns(i)[k * pattern.stride_of_row(i)];
    const auto column = column_partitioner->local_to_global(j);
    return double(row * dof_handler_columns.n_dofs() + column);
  };

  /*
   * Write the owned rows, warp by warp in the vectorized row index
   * region, and import the ghost rows:
   */

  for (unsigned int i = 0; i < n_internal; i += simd_width)
    for (unsigned int k = 0; k < pattern.row_length(i); ++k) {
      VA entry;
      for (unsigned int lane = 0; lane < simd_width; ++lane)
        entry[lane] = value(i + lane, k);
      matrix.write_entry(entry, i, k);
    }
  for (unsigned int i = n_internal; i < n_owned; ++i)
    for (unsigned int k = 0; k < pattern.row_length(i); ++k)
      matrix.write_entry(value(i, k), i, k);
  matrix.update_ghost_rows();

  /* Scalar and vectorized access have to agree: */

  bool simd_rows_match = true;
  for (unsigned int i = 0; i < n_internal; i += simd_width)
    for (unsigned int k = 0; k < pattern.row_length(i); ++k) {
      const auto entry = matrix.template read_entry<VA>(i, k);
      for (unsigned int lane = 0; lane < simd_width; ++lane) {
        simd_rows_match &= (entry[lane] == value(i + lane, k));
        simd_rows_match &= (matrix.read_entry(i + lane, k) == entry[lane]);
      }
    }

  bool ghost_rows_match = true;
  for (unsigned int i = n_owned; i < n_rows; ++i)
    for (unsigned int k = 0; k < pattern.row_length(i); ++k)
      ghost_rows_match &= (matrix.read_entry(i, k) == value(i, k));

  /* Set all entries to one and add the ghost rows to the owned rows: */

  double sum_before = 0.;
  for (unsigned int i = 0; i < n_rows; ++i)
    for (unsigned int k = 0; k < pattern.row_length(i); ++k) {
      matrix.write_entry(1., i, k);
      sum_before += 1.;
    }
  matrix.compress(VectorOperation::add);

  double sum_after = 0.;
  for (unsigned int i = 0; i < n_owned; ++i)
    for (unsigned int k = 0; k < pattern.row_length(i); ++k)
      sum_after += matrix.read_entry(i, k);

  const double n_vectorized_rows = global_sum(n_internal);
  const bool complete = global_sum(n_owned_entries) == double(n_dofs_dg);
  const bool simd_matching = global_and(simd_rows_match);
  const bool matching = global_and(ghost_rows_match);
  const bool preserved = global_sum(sum_before) == global_sum(sum_after);

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::cout << std::boolalpha << title << std::endl
              << "  has vectorized rows: " << (n_vectorized_rows > 0.)
              << std::endl
              << "  owned rows contain every dG degree of freedom once: "
              << complete << std::endl
              << "  scalar and vectorized access agree: " << simd_matching
              << std::endl
              << "  ghost rows match after update_ghost_rows(): " << matching
              << std::endl
              << "  compress(add) preserves the sum of all entries: "
              << preserved << std::endl;
}


int main(int argc, char *argv[])
{
  using namespace dealii;

  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  parallel::distributed::Triangulation<2> triangulation(MPI_COMM_WORLD);
  GridGenerator::hyper_cube(triangulation);
  triangulation.refine_global(3);

  DoFHandler<2> dof_handler_cg(triangulation);
  DoFHandler<2> dof_handler_dg(triangulation);
  dof_handler_cg.distribute_dofs(FE_Q<2>(1));
  dof_handler_dg.distribute_dofs(FE_DGQ<2>(1));

  test("cG rows, dG columns:", dof_handler_cg, dof_handler_dg, false);
  test("dG rows, cG columns:", dof_handler_dg, dof_handler_cg, true);
}
