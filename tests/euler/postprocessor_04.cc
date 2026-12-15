//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/base/mpi_ensemble.h>
#include <ryujin/discretization/discretization.h>
#include <ryujin/discretization/offline_data.h>
#include <ryujin/euler/hyperbolic_description.h>
#include <ryujin/stub/parabolic_system.h>
#include <ryujin/typed/postprocessor.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>

#include <iostream>
#include <numeric>
#include <sstream>

//
// Test Postprocessor::register_quantities(): We register a callback that
// computes the two quantities
//   f_1 = 2 rho,   f_2 = E - rho
// from the state vector and check that both variants of extract() return
// their values.
//

using namespace ryujin;
using namespace dealii;

using HyperbolicDescription = Euler::HyperbolicDescription;

constexpr int dim = 2;
using Number = NUMBER;

using HyperbolicSystem = typename HyperbolicDescription::HyperbolicSystem;
using ParabolicSystem = StubParabolicSystem;
using SystemView = typename HyperbolicSystem::template View<dim, Number>;

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  /* Set up a small rectangular domain and the corresponding offline data: */

  MPIEnsemble mpi_ensemble(MPI_COMM_WORLD);

  HyperbolicSystem hyperbolic_system;
  ParabolicSystem parabolic_system;
  Discretization<dim> discretization(mpi_ensemble);
  OfflineData<dim, dim, Number> offline_data(mpi_ensemble, discretization);

  std::stringstream parameters;
  parameters << "subsection Discretization\n"
             << "  set geometry        = rectangular domain\n"
             << "  set mesh refinement = 1\n"
             << "end\n";
  ParameterAcceptor::initialize(parameters);

  discretization.prepare("test");
  offline_data.prepare(SystemView::problem_dimension,
                       SystemView::n_precomputed_values);

  const auto &scalar_partitioner = offline_data.scalar_partitioner();
  const unsigned int n_owned = offline_data.n_locally_owned();

  /* Populate a state vector with rho = 1 + i / 8 and E = 4 + i / 4: */

  StateVector<Number> state_vector;
  auto &[U, Q, U_dynamic, Q_dynamic] = state_vector;
  U.reinit_with_scalar_partitioner(scalar_partitioner,
                                   SystemView::problem_dimension,
                                   TransferPolicy::implicit_transfers);
  Q.reinit_with_scalar_partitioner(scalar_partitioner,
                                   SystemView::n_precomputed_values,
                                   TransferPolicy::implicit_transfers);

  MultiComponentVector<Number> initial_precomputed;
  initial_precomputed.reinit_with_scalar_partitioner(
      scalar_partitioner,
      SystemView::n_initial_precomputed_values,
      TransferPolicy::implicit_transfers);

  {
    const auto U_view = U.view<SystemView::problem_dimension>();
    for (unsigned int i = 0; i < n_owned; ++i) {
      typename SystemView::state_type U_i;
      U_i[0] = 1. + 0.125 * i;
      U_i[dim + 1] = 4. + 0.25 * i;
      U_view.write_tensor(U_i, i);
    }
    U_view.update_ghost_values();
  }

  /* Set up the postprocessor and register the two quantities: */

  Postprocessor<HyperbolicDescription, dim, Number> postprocessor(
      offline_data, hyperbolic_system, parabolic_system, initial_precomputed);

  std::vector<ScalarVector<Number>> fields(2);
  for (auto &it : fields)
    it.reinit_with_scalar_partitioner(
        scalar_partitioner, 1, TransferPolicy::implicit_transfers);

  postprocessor.register_quantities(
      {"f_1", "f_2"},
      [&](const StateVector<Number> &state_vector) -> const auto & {
        const auto U_view =
            state_vector.state.view<SystemView::problem_dimension>();
        const auto f_1_view = fields[0].view<1>();
        const auto f_2_view = fields[1].view<1>();

        for (unsigned int i = 0; i < n_owned; ++i) {
          const auto U_i = U_view.template read_tensor<Number>(i);
          f_1_view.write_entry(Number(2.) * U_i[0], i);
          f_2_view.write_entry(U_i[dim + 1] - U_i[0], i);
        }
        return fields;
      });

  const auto selection = postprocessor.prepare({"f_2", "rho", "f_1"});
  const unsigned int n_selected = selection.size();

  /* The exact value of the k-th selected quantity: */
  const auto exact = [](const unsigned int k, const unsigned int i) {
    const Number rho = 1. + 0.125 * i;
    const Number E = 4. + 0.25 * i;
    return k == 0 ? E - rho : (k == 1 ? rho : Number(2.) * rho);
  };

  /* The field variant of extract(): */

  {
    const auto components = postprocessor.extract(selection, state_vector);

    bool match = true;
    for (unsigned int k = 0; k < n_selected; ++k)
      for (unsigned int i = 0; i < n_owned; ++i)
        match &= components[k].local_element(i) == exact(k, i);

    std::cout << "field: " << (match ? "match" : "mismatch") << std::endl;
  }

  /* The gather variant of extract(): */

  {
    Mirrored<unsigned int *> indices("indices");
    indices.reinit(n_owned, TransferPolicy::implicit_transfers);
    std::iota(indices.view(), indices.view() + n_owned, 0u);

    Mirrored<Number *> values("values");
    values.reinit(n_selected * n_owned, TransferPolicy::implicit_transfers);

    postprocessor.extract(
        selection,
        state_vector,
        std::as_const(indices).template view<selected_memory_space_t>(),
        n_owned,
        values.template view<selected_memory_space_t>());

    const auto *result = std::as_const(values).view();

    bool match = true;
    for (unsigned int k = 0; k < n_selected; ++k)
      for (unsigned int i = 0; i < n_owned; ++i)
        match &= result[i * n_selected + k] == exact(k, i);

    std::cout << "gather: " << (match ? "match" : "mismatch") << std::endl;
  }
}
