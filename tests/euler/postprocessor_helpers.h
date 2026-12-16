//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/gpu.h>
#include <ryujin/base/mpi_ensemble.h>
#include <ryujin/discretization/discretization.h>
#include <ryujin/discretization/offline_data.h>
#include <ryujin/euler/hyperbolic_description.h>
#include <ryujin/interface/parabolic_system.h>
#include <ryujin/typed/postprocessor.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>

//
// Common setup of the tests postprocessor_01 and postprocessor_02.
//

using namespace ryujin;
using namespace dealii;

using HyperbolicDescription = Euler::HyperbolicDescription;

constexpr int dim = 2;
using Number = NUMBER;

using HyperbolicSystem = typename HyperbolicDescription::HyperbolicSystem;
using SystemView = typename HyperbolicSystem::template View<dim, Number>;

/*
 * A parabolic system with a single dynamic state component "phi":
 */
class ParabolicSystem final : public Interface::ParabolicSystem
{
public:
  ParabolicSystem()
      : Interface::ParabolicSystem(
            "Test", {{{"phi"}, {"phi"}, {"phi"}}}, {}, "/ParabolicSystem")
  {
  }
};


/*
 * Set up and populate a state vector with a single dynamic state component
 * and an (empty) initial precomputed vector. We use an implicit transfer
 * policy so that we can create views on both memory spaces.
 */
void populate(const OfflineData<dim, dim, Number> &offline_data,
              StateVector<Number> &state_vector,
              MultiComponentVector<Number> &initial_precomputed)
{
  const auto &scalar_partitioner = offline_data.scalar_partitioner();
  const auto policy = TransferPolicy::implicit_transfers;

  auto &[U, Q, U_dynamic, Q_dynamic] = state_vector;
  U.reinit_with_scalar_partitioner(
      scalar_partitioner, SystemView::problem_dimension, policy);
  Q.reinit_with_scalar_partitioner(
      scalar_partitioner, SystemView::n_precomputed_values, policy);

  initial_precomputed.reinit_with_scalar_partitioner(
      scalar_partitioner, SystemView::n_initial_precomputed_values, policy);

  U_dynamic.resize(1);
  auto &phi = U_dynamic[0];
  phi.reinit_with_scalar_partitioner(scalar_partitioner, 1, policy);

  const auto U_view = U.view<SystemView::problem_dimension>();
  const auto precomputed_view = Q.view<SystemView::n_precomputed_values>();
  const auto phi_view = phi.view<1>();

  for (unsigned int i = 0; i < offline_data.n_locally_owned(); ++i) {
    /* Use the global dof index so that the values are rank independent: */
    const auto index = Number(scalar_partitioner->local_to_global(i));

    typename SystemView::state_type U_i;
    U_i[0] = 1. + 0.125 * index;      /* rho */
    U_i[1] = 0.125 * index;           /* m_1 */
    U_i[2] = -0.25 + 0.0625 * index;  /* m_2 */
    U_i[dim + 1] = 4. + 0.25 * index; /* E   */
    U_view.write_tensor(U_i, i);

    typename SystemView::precomputed_type precomputed_i;
    for (unsigned int d = 0; d < SystemView::n_precomputed_values; ++d)
      precomputed_i[d] = 100. * (d + 1) + index;
    precomputed_view.write_tensor(precomputed_i, i);

    phi_view.write_entry(0.5 * index, i);
  }

  U_view.update_ghost_values();
  precomputed_view.update_ghost_values();
  phi_view.update_ghost_values();
}


/*
 * Extract all selected components at the degrees of freedom listed in
 * @p order with the gather variant of extract() on the selected memory
 * space. The value of component k at order[p] is stored at position
 * p * selection.size() + k.
 */
std::vector<Number> extract_gather(
    const Interface::Postprocessor<dim, Number> &postprocessor,
    const Interface::Postprocessor<dim, Number>::Selection &selection,
    const StateVector<Number> &state_vector,
    const std::vector<unsigned int> &order)
{
  const unsigned int n_points = order.size();
  const unsigned int n_values = selection.size() * n_points;

  Mirrored<unsigned int *> indices("extract_gather_indices");
  indices.reinit(n_points, TransferPolicy::implicit_transfers);
  std::copy(order.begin(), order.end(), indices.view());

  Mirrored<Number *> values("extract_gather_values");
  values.reinit(n_values, TransferPolicy::implicit_transfers);

  postprocessor.extract(
      selection,
      state_vector,
      std::as_const(indices).template view<selected_memory_space_t>(),
      n_points,
      values.template view<selected_memory_space_t>());

  const auto *result = std::as_const(values).view();
  return {result, result + n_values};
}
