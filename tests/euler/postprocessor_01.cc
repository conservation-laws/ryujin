//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "postprocessor_helpers.h"

//
// Test the Postprocessor: We set up a small rectangular domain, populate
// a state vector with synthetic data and extract a selection of conserved,
// primitive, precomputed, and dynamic state components. All components are
// extracted with the field variant of extract() (printed as "host"), and
// at all locally owned degrees of freedom with the gather variant of
// extract() on the selected memory space (printed as "device").
//

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::setprecision(10);
  std::cout << std::scientific;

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

  const unsigned int n_owned = offline_data.n_locally_owned();

  StateVector<Number> state_vector;
  MultiComponentVector<Number> initial_precomputed;
  populate(offline_data, state_vector, initial_precomputed);

  /* Set up the postprocessor: */

  Postprocessor<HyperbolicDescription, dim, Number> postprocessor(
      offline_data, hyperbolic_system, parabolic_system, initial_precomputed);

  const std::vector<std::string> selected{
      "rho", "m_1", "E", "v_1", "p", "s", "eta_h", "phi"};
  const auto selection = postprocessor.prepare(selected);
  const unsigned int n_selected = selection.size();

  /* Field variant and gather variant on the selected memory space: */

  const auto field = postprocessor.extract(selection, state_vector);

  std::vector<unsigned int> order(n_owned);
  std::iota(order.begin(), order.end(), 0u);
  const auto gathered =
      extract_gather(postprocessor, selection, state_vector, order);

  std::cout << "n_locally_owned = " << n_owned << "\n";

  for (unsigned int k = 0; k < n_selected; ++k) {
    std::cout << "\ncomponent \"" << selected[k] << "\":\n";
    for (unsigned int i = 0; i < n_owned; ++i) {
      std::cout << "  i = " << i                           //
                << "  host: " << field[k].local_element(i) //
                << "  device: " << gathered[i * n_selected + k] << "\n";
    }
  }
}
