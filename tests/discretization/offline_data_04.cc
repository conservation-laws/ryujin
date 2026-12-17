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
#include <deal.II/base/tensor.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>

//
// Test the broken ansatz, a discontinuous ansatz without face coupling.
// The stencil and all matrices have to be the cell-local, unassembled ones
// of the continuous variant of the finite element space: summing the c_ij
// over collocated degrees of freedom has to recover the c_ij of the
// continuous ansatz, which are skew symmetric away from the boundary.
//

using namespace ryujin;
using namespace dealii;

template <int dim>
void test(const std::string &ansatz, const unsigned int dofs_per_cell)
{
  MPIEnsemble mpi_ensemble(MPI_COMM_WORLD);

  Discretization<dim> discretization(mpi_ensemble);
  OfflineData<dim, dim, NUMBER> offline_data(mpi_ensemble, discretization);
  std::stringstream parameters(domain<dim>(ansatz, 2));
  ParameterAcceptor::initialize(parameters);

  discretization.prepare("test");
  offline_data.prepare(/*problem dimension*/ 1, /*precomputed values*/ 1);

  const unsigned int n_owned = offline_data.n_locally_owned();
  const auto sparsity = offline_data.sparsity_pattern().view();
  const auto cij = offline_data.cij_matrix().view();
  const auto lumped = offline_data.lumped_mass_matrix().template view<1>();

  /* Identify collocated degrees of freedom by their support point: */
  using Index = std::array<long, dim>;
  std::vector<Index> collocated;
  for (const auto &point : offline_data.support_points()) {
    Index index;
    for (unsigned int d = 0; d < dim; ++d)
      index[d] = std::lround(point[d] * 1.e8);
    collocated.push_back(index);
  }

  bool cell_local_stencil = true;
  double mass = 0.;
  double row_sum = 0.;
  double symmetric_part = 0.;
  std::size_t n_pairs = 0;
  std::map<std::pair<Index, Index>, Tensor<1, dim>> assembled;

  for (unsigned int i = 0; i < n_owned; ++i) {
    const unsigned int row_length = sparsity.row_length(i);
    const unsigned int stride = sparsity.stride_of_row(i);
    const unsigned int *js = sparsity.columns(i);

    cell_local_stencil &= (row_length == dofs_per_cell);
    mass += lumped.read_entry(i);
    n_pairs += row_length - 1;

    Tensor<1, dim> sum;
    for (unsigned int c = 0; c < row_length; ++c) {
      const Tensor<1, dim> c_ij = cij.read_tensor(i, c);
      const Tensor<1, dim> c_ji = cij.read_transposed_tensor(i, c);
      sum += c_ij;
      symmetric_part = std::max(symmetric_part, (c_ij + c_ji).norm());
      assembled[{collocated[i], collocated[js[c * stride]]}] += c_ij;
    }
    row_sum = std::max(row_sum, sum.norm());
  }

  std::set<Index> boundary;
  for (const auto &entry : offline_data.boundary_map())
    boundary.insert(collocated[std::get<0>(entry)]);

  double assembled_symmetric_part = 0.;
  for (const auto &[pair, c_ij] : assembled) {
    const auto &[i, j] = pair;
    if (boundary.count(i) != 0 && boundary.count(j) != 0)
      continue;
    const auto c_ji = assembled.at({j, i});
    assembled_symmetric_part =
        std::max(assembled_symmetric_part, (c_ij + c_ji).norm());
  }

  std::cout << std::boolalpha << ansatz << ", " << dim << "D" << std::endl
            << "  discontinuous ansatz: "
            << offline_data.have_discontinuous_ansatz() << std::endl
            << "  face coupling: " << offline_data.have_face_coupling()
            << std::endl
            << "  broken ansatz: " << offline_data.have_broken_ansatz()
            << std::endl
            << "  cell-local stencil: " << cell_local_stencil << std::endl
            << "  mass equals measure: "
            << (std::abs(mass - offline_data.measure_of_omega()) < 1.e-10)
            << std::endl
            << "  row sums of c_ij vanish: " << (row_sum < 1.e-10) << std::endl
            << "  cell-local c_ij skew symmetric: " << (symmetric_part < 1.e-10)
            << std::endl
            << "  assembled c_ij skew symmetric: "
            << (assembled_symmetric_part < 1.e-10) << std::endl
            << "  all pairs are coupling boundary pairs: "
            << (offline_data.coupling_boundary_pairs().size() == n_pairs)
            << std::endl;

  ParameterAcceptor::clear();
}


int main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  test<2>("broken Q1", 4);
  test<2>("broken Q2", 9);
  test<3>("broken Q1", 8);
}
