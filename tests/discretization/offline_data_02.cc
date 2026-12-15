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

#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

//
// Test OfflineData::update_geometry(): After moving the mesh, the update
// has to keep the numbering, sparsity pattern and partitioners and has to
// reproduce all geometric data of a prepare() on the moved mesh, entry by
// entry. Moving the mesh back has to reproduce the initial data. The
// "merging corners" configuration changes the length of the boundary map.
//

using namespace ryujin;
using namespace dealii;

namespace
{
  using Data = std::map<std::string, std::vector<double>>;

  /* Return all topological and all geometric data: */
  template <int dim, typename Number>
  std::pair<Data, Data>
  take_snapshot(const OfflineData<dim, dim, Number> &offline_data)
  {
    Data topology, geometry;

    const unsigned int n_owned = offline_data.n_locally_owned();
    const auto sparsity = offline_data.sparsity_pattern().view();

    auto &columns = topology["sparsity pattern"];
    for (unsigned int i = 0; i < n_owned; ++i) {
      const unsigned int stride = sparsity.stride_of_row(i);
      const unsigned int *js = sparsity.columns(i);
      for (unsigned int c = 0; c < sparsity.row_length(i); ++c)
        columns.push_back(js[c * stride]);
      columns.push_back(-1.);
    }

    const auto read = [&](const std::string &name,
                          const auto &matrix,
                          const bool with_transposed) {
      const auto view = matrix.view();
      auto &entries = geometry[name];
      for (unsigned int i = 0; i < n_owned; ++i)
        for (unsigned int c = 0; c < sparsity.row_length(i); ++c) {
          entries.push_back(view.read_entry(i, c));
          if (with_transposed)
            entries.push_back(view.read_transposed_entry(i, c));
        }
    };

    read("mass", offline_data.mass_matrix(), true);
    read("betaij", offline_data.betaij_matrix(), true);
    if (offline_data.have_discontinuous_ansatz()) {
      read("mass_inverse", offline_data.mass_matrix_inverse(), true);
      read("incidence", offline_data.incidence_matrix(), false);
    }

    const auto cij = offline_data.cij_matrix().view();
    auto &cij_entries = geometry["cij"];
    for (unsigned int i = 0; i < n_owned; ++i)
      for (unsigned int c = 0; c < sparsity.row_length(i); ++c) {
        const Tensor<1, dim> entry = cij.read_tensor(i, c);
        const Tensor<1, dim> transposed = cij.read_transposed_tensor(i, c);
        for (unsigned int d = 0; d < dim; ++d) {
          cij_entries.push_back(entry[d]);
          cij_entries.push_back(transposed[d]);
        }
      }

    topology["index ranges"] = {double(offline_data.n_locally_owned()),
                                double(offline_data.n_locally_internal()),
                                double(offline_data.n_locally_relevant()),
                                double(offline_data.n_export_indices())};

    const auto &dg_to_cg = offline_data.dg_to_cg_index_map();
    topology["dg_to_cg"].assign(dg_to_cg.begin(), dg_to_cg.end());
    const auto &cg_to_dg = offline_data.cg_to_dg_index_map();
    topology["cg_to_dg"].assign(cg_to_dg.begin(), cg_to_dg.end());

    const auto &boundary_indices = offline_data.boundary_indices();
    const auto *boundary_index = boundary_indices.view();
    topology["boundary indices"].assign(
        boundary_index, boundary_index + boundary_indices.size());

    const auto &pairs = offline_data.coupling_boundary_pairs();
    const auto *pair = pairs.view();
    auto &coupling = topology["coupling boundary pairs"];
    for (std::size_t k = 0; k < pairs.size(); ++k) {
      coupling.push_back(pair[k].i);
      coupling.push_back(pair[k].col_idx);
      coupling.push_back(pair[k].j);
    }

    for (const auto &point : offline_data.support_points())
      for (unsigned int d = 0; d < dim; ++d)
        geometry["support points"].push_back(point[d]);

    const auto lumped = offline_data.lumped_mass_matrix().template view<1>();
    const auto inverse =
        offline_data.lumped_mass_matrix_inverse().template view<1>();
    for (unsigned int i = 0; i < offline_data.n_locally_relevant(); ++i) {
      geometry["lumped mass"].push_back(lumped.read_entry(i));
      geometry["lumped mass inverse"].push_back(inverse.read_entry(i));
    }

    const auto read_boundary_map = [&](auto &target, const auto &map) {
      for (const auto &[i, normal, normal_mass, boundary_mass, id, x] : map) {
        target.push_back(i);
        target.push_back(normal_mass);
        target.push_back(boundary_mass);
        target.push_back(id);
        for (unsigned int d = 0; d < dim; ++d) {
          target.push_back(normal[d]);
          target.push_back(x[d]);
        }
      }
    };

    read_boundary_map(geometry["boundary map"], offline_data.boundary_map());
    const auto &slots = offline_data.boundary_slots();
    geometry["boundary slots"].assign(slots.begin(), slots.end());

    const auto &level_mass = offline_data.level_lumped_mass_matrix();
    const auto &level_map = offline_data.level_boundary_map();
    for (unsigned int level = 0; level < level_mass.size(); ++level) {
      const auto &mass = level_mass[level];
      auto &target = geometry["level mass"];
      target.insert(target.end(), mass.begin(), mass.end());
      read_boundary_map(geometry["level boundary map"], level_map[level]);
    }

    return {topology, geometry};
  }


  void print_comparison(const std::string &label,
                        const Data &left,
                        const Data &right)
  {
    std::string result;
    for (const auto &[name, left_values] : left) {
      const auto &right_values = right.at(name);
      double difference = 0.;
      if (left_values.size() != right_values.size())
        difference = std::numeric_limits<double>::infinity();
      else
        for (std::size_t k = 0; k < left_values.size(); ++k)
          difference =
              std::max(difference, std::abs(left_values[k] - right_values[k]));

      /* The level mass is stored in single precision. */
      const double tolerance = name == "level mass" ? 1.e-4 : 1.e-10;
      if (Utilities::MPI::max(difference, MPI_COMM_WORLD) > tolerance)
        result += " [" + name + "]";
    }

    if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << "  " << label << ":" << (result.empty() ? " ok" : result)
                << std::endl;
  }
} // namespace


template <int dim>
void test(const std::string &name,
          const std::string &parameter_string,
          const auto &transformation)
{
  MPIEnsemble mpi_ensemble(MPI_COMM_WORLD);
  const bool is_root = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;

  if (is_root)
    std::cout << name << std::endl;

  /* Pairs of topological and geometric data: */
  std::pair<Data, Data> initial, updated, restored, fresh;

  {
    Discretization<dim> discretization(mpi_ensemble);
    OfflineData<dim, dim, NUMBER> offline_data(mpi_ensemble, discretization);
    std::stringstream parameters(parameter_string);
    ParameterAcceptor::initialize(parameters);

    const auto n_boundary_map_entries = [&]() {
      return Utilities::MPI::sum(double(offline_data.boundary_map().size()),
                                 MPI_COMM_WORLD);
    };

    discretization.prepare("test");
    offline_data.prepare(/*problem dimension*/ 1, /*precomputed values*/ 1);
    initial = take_snapshot(offline_data);
    const auto partitioner = offline_data.scalar_partitioner();
    const double measure = offline_data.measure_of_omega();
    const double n_entries = n_boundary_map_entries();

    discretization.transformation() = transformation;
    discretization.update_mapping();
    offline_data.update_geometry();
    updated = take_snapshot(offline_data);

    const double n_entries_updated = n_boundary_map_entries();
    if (is_root)
      std::cout << "  measure of omega: " << measure << " -> "
                << offline_data.measure_of_omega() << std::endl
                << "  boundary map entries: " << n_entries << " -> "
                << n_entries_updated << std::endl
                << "  partitioner kept: "
                << (partitioner == offline_data.scalar_partitioner())
                << std::endl;

    discretization.transformation() = nullptr;
    discretization.update_mapping();
    offline_data.update_geometry();
    restored = take_snapshot(offline_data);

    ParameterAcceptor::clear();
  }

  {
    Discretization<dim> discretization(mpi_ensemble);
    OfflineData<dim, dim, NUMBER> offline_data(mpi_ensemble, discretization);
    std::stringstream parameters(parameter_string);
    ParameterAcceptor::initialize(parameters);

    discretization.prepare("test");
    discretization.transformation() = transformation;
    discretization.update_mapping();
    offline_data.prepare(/*problem dimension*/ 1, /*precomputed values*/ 1);
    fresh = take_snapshot(offline_data);

    ParameterAcceptor::clear();
  }

  const auto &[topology, geometry] = updated;
  print_comparison("topology unchanged", initial.first, topology);
  print_comparison("topology matches prepare", fresh.first, topology);
  print_comparison("geometry matches prepare", fresh.second, geometry);
  print_comparison("geometry restored", initial.second, restored.second);
}


int main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  /* A transformation that is periodic in y direction: */
  const auto deformed = [](const auto &, const Point<2> &x) -> Point<2> {
    return {x[0] + 0.1 * std::sin(numbers::PI * x[1]),
            x[1] + 0.1 * x[0] * x[0]};
  };

  const auto sheared = [](const auto &, const Point<2> &x) -> Point<2> {
    return {x[0], x[1] + 2. * x[0]};
  };

  const std::string slip = "    set boundary condition bottom = slip\n"
                           "    set boundary condition top = slip\n";

  test<2>("cG Q1", domain<2>("cG Q1", 3), deformed);
  test<2>("cG Q2", domain<2>("cG Q2", 2), deformed);
  test<2>("cG Q1 periodic", domain<2>("cG Q1", 3, "", periodic_y), deformed);
  test<2>("cG Q2 hanging", domain<2>("cG Q2", 2, hanging), deformed);
  test<2>("cG Q1 merging corners", domain<2>("cG Q1", 3, "", slip), sheared);
  test<2>("dG Q1", domain<2>("dG Q1", 3), deformed);
  test<2>("dG Q2 periodic", domain<2>("dG Q2", 2, "", periodic_y), deformed);

  test<3>("cG Q1 3D",
          domain<3>("cG Q1", 2, "", "    set subdivisions x = 1\n"),
          [](const auto &, const Point<3> &x) -> Point<3> {
            return {x[0], x[1], x[2] + 0.25 * x[2] * x[0] * x[0]};
          });
}
