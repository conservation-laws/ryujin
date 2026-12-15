//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "postprocessor_helpers.h"

//
// Test the gather variant of Postprocessor::extract(): We set up a small
// rectangular domain, populate a state vector with synthetic data and
// extract a selection of conserved, primitive, precomputed, and dynamic
// state components at all locally owned degrees of freedom, once in
// reversed order (printed as "host") and once in natural order (printed as
// "device"). Both results are printed and compared against the vectors
// returned by the field variant of extract().
//
// Note that Euler has no initial precomputed values. This code path
// remains covered by the shallow water regression tests.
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

  AssertThrow(n_selected == selected.size(), dealii::ExcInternalError());

  /* Gather in natural and in reversed order: */

  std::vector<unsigned int> order(n_owned);
  std::iota(order.begin(), order.end(), 0u);
  const auto natural =
      extract_gather(postprocessor, selection, state_vector, order);

  std::reverse(order.begin(), order.end());
  const auto reversed =
      extract_gather(postprocessor, selection, state_vector, order);

  /* And compare against the field variant of extract(): */

  const auto reference = postprocessor.extract(selection, state_vector);

  std::cout << "n_locally_owned = " << n_owned << "\n";

  for (unsigned int k = 0; k < n_selected; ++k) {
    std::cout << "\ncomponent \"" << selected[k] << "\":\n";

    Number reversed_difference = 0.;
    Number natural_difference = 0.;

    for (unsigned int i = 0; i < n_owned; ++i) {
      const auto reversed_i = reversed[(n_owned - 1 - i) * n_selected + k];
      const auto natural_i = natural[i * n_selected + k];
      const auto reference_i = reference[k].local_element(i);

      std::cout << "  i = " << i            //
                << "  host: " << reversed_i //
                << "  device: " << natural_i << "\n";

      reversed_difference =
          std::max(reversed_difference, std::abs(reversed_i - reference_i));
      natural_difference =
          std::max(natural_difference, std::abs(natural_i - reference_i));
    }

    std::cout << "  difference to extract(): host: " << reversed_difference
              << "  device: " << natural_difference << "\n";
  }
}
