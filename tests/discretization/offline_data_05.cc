//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "offline_data_helpers.h"

#include <ryujin/base/mpi_ensemble.h>
#include <ryujin/discretization/discretization.h>
#include <ryujin/discretization/offline_data.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

//
// Test the collocation pattern of a discontinuous ansatz: every row is a
// degree of freedom of the continuous finite element space and holds all
// collocated degrees of freedom of the ansatz. We average a vector over
// collocated degrees of freedom: for every row we gather the mass weighted
// average and write it into the locally owned columns of the row.
//

using namespace ryujin;
using namespace dealii;

template <int dim>
void test(const std::string &ansatz, const std::string &extra = "")
{
  MPIEnsemble mpi_ensemble(MPI_COMM_WORLD);

  Discretization<dim> discretization(mpi_ensemble);
  OfflineData<dim, dim, NUMBER> offline_data(mpi_ensemble, discretization);
  std::stringstream parameters(domain<dim>(ansatz, 2, extra));
  ParameterAcceptor::initialize(parameters);

  discretization.prepare("test");
  offline_data.prepare(/*problem dimension*/ 1, /*precomputed values*/ 1);

  const unsigned int n_owned = offline_data.n_locally_owned();
  const auto &partitioner = offline_data.scalar_partitioner();
  const auto pattern = offline_data.collocation_pattern().view();
  const auto lumped = offline_data.lumped_mass_matrix().template view<1>();

  const auto global_and = [](const bool value) {
    return Utilities::MPI::min(value ? 1 : 0, MPI_COMM_WORLD) == 1;
  };

  /* Every locally owned degree of freedom shows up in exactly one row: */

  std::vector<unsigned int> count(n_owned, 0);
  for (unsigned int row = 0; row < pattern.n_rows(); ++row)
    for (unsigned int k = 0; k < pattern.row_length(row); ++k)
      if (const auto j = pattern.columns(row)[k]; j < n_owned)
        ++count[j];
  const bool owned_once = std::all_of(
      count.begin(), count.end(), [](const auto it) { return it == 1; });

  /*
   * Average the vector u and return the largest deviation of a column
   * from the average of its row. The ghost columns of a row have been
   * averaged on another MPI rank, they only match if all rows are
   * complete:
   */

  using Vector = LinearAlgebra::distributed::Vector<NUMBER>;

  const auto average = [&](Vector &u, Vector &u_bar) {
    u.update_ghost_values();

    std::vector<NUMBER> averages(pattern.n_rows());
    for (unsigned int row = 0; row < pattern.n_rows(); ++row) {
      const unsigned int *js = pattern.columns(row);
      NUMBER mass = 0.;
      NUMBER sum = 0.;
      for (unsigned int k = 0; k < pattern.row_length(row); ++k) {
        mass += lumped.read_entry(js[k]);
        sum += lumped.read_entry(js[k]) * u.local_element(js[k]);
      }
      averages[row] = sum / mass;
      for (unsigned int k = 0; k < pattern.row_length(row); ++k)
        if (js[k] < n_owned)
          u_bar.local_element(js[k]) = averages[row];
    }

    u_bar.update_ghost_values();

    NUMBER deviation = 0.;
    for (unsigned int row = 0; row < pattern.n_rows(); ++row)
      for (unsigned int k = 0; k < pattern.row_length(row); ++k)
        deviation =
            std::max(deviation,
                     std::abs(u_bar.local_element(pattern.columns(row)[k]) -
                              averages[row]));
    return deviation;
  };

  Vector u(partitioner);
  Vector u_bar(partitioner);

  /* A discontinuous vector: the averaging has to preserve the mass. */

  for (unsigned int i = 0; i < n_owned; ++i)
    u.local_element(i) = std::sin(1. + partitioner->local_to_global(i));
  const bool complete = average(u, u_bar) < 1.e-12;

  NUMBER defect = 0.;
  for (unsigned int i = 0; i < n_owned; ++i)
    defect +=
        lumped.read_entry(i) * (u.local_element(i) - u_bar.local_element(i));
  const bool conservative =
      std::abs(Utilities::MPI::sum(defect, MPI_COMM_WORLD)) < 1.e-12;

  /* A continuous vector: the averaging has to reproduce it. */

  const auto &support_points = offline_data.support_points();
  for (unsigned int i = 0; i < n_owned; ++i)
    u.local_element(i) = support_points[i][0] + 2. * support_points[i][1];
  average(u, u_bar);

  NUMBER difference = 0.;
  for (unsigned int i = 0; i < n_owned; ++i)
    difference = std::max(
        difference, std::abs(u.local_element(i) - u_bar.local_element(i)));

  const bool all_owned_once = global_and(owned_once);
  const bool all_complete = global_and(complete);
  const bool reproduced = global_and(difference < 1.e-12);

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::cout << std::boolalpha << ansatz << ", " << dim << "D"
              << (extra.empty() ? "" : ", hanging nodes") << std::endl
              << "  every owned degree of freedom is in exactly one row: "
              << all_owned_once << std::endl
              << "  all rows are complete: " << all_complete << std::endl
              << "  averaging preserves the mass: " << conservative << std::endl
              << "  averaging reproduces a continuous vector: " << reproduced
              << std::endl;

  ParameterAcceptor::clear();
}


int main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  test<2>("broken Q1");
  test<2>("broken Q2");
  test<3>("broken Q1");
  test<2>("broken Q1", hanging);
  test<2>("dG Q1");
  test<3>("dG Q1");
}
