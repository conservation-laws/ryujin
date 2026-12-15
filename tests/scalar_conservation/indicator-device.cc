//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/scalar_conservation/indicator.h>

#include "../device_test.h"

//
// Test that the IndicatorView can be used on the device memory space: We
// run the stencil-based indicator (reset(), accumulate(), alpha()) over a
// set of states on the host and on the default memory space and print both
// results.
//
// We set nondefault runtime parameters. The flux and its gradient are
// evaluated on the host and stored as precomputed values.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 1;
constexpr unsigned int n_states = 8;

constexpr Quantity quantities[]{{"evc_factor", 1}, {"alpha", 1}};
constexpr unsigned int n_results = n_entries(quantities);


template <typename MemorySpace>
auto compute_quantities(
    const ScalarConservation::HyperbolicSystem &hyperbolic_system,
    const ScalarConservation::Indicator<double> &indicator,
    MultiComponentVector<double> &U,
    MultiComponentVector<double> &precomputed,
    MultiComponentVector<double> &initial_precomputed)
{
  using SystemView =
      ScalarConservation::HyperbolicSystemView<dim, double, MemorySpace>;

  const auto system_view = hyperbolic_system.view<dim, double, MemorySpace>();
  const auto indicator_view = indicator.view<dim, double, MemorySpace>();

  U.move_to_memory_space<MemorySpace>();
  precomputed.move_to_memory_space<MemorySpace>();
  initial_precomputed.move_to_memory_space<MemorySpace>();

  const auto U_view = U.view<problem_dimension, MemorySpace>();
  const typename SystemView::PrecomputedVectorView pv =
      precomputed.view<SystemView::n_precomputed_values, MemorySpace>();
  const typename SystemView::InitialPrecomputedVectorView ipv =
      initial_precomputed
          .view<SystemView::n_initial_precomputed_values, MemorySpace>();

  /* Two c_ij vectors and a scaled measure used for the stencil: */

  dealii::Tensor<1, dim, double> c_ij_1;
  c_ij_1[0] = 0.25;
  c_ij_1[1] = 0.5;

  dealii::Tensor<1, dim, double> c_ij_2;
  c_ij_2[0] = -0.5;
  c_ij_2[1] = 0.125;

  const double hd_i = 0.01;

  return evaluate<MemorySpace>(n_states, [=](const unsigned int i) {
    const unsigned int j_1 = (i + 1) % n_states;
    const unsigned int j_2 = (i + 7) % n_states;
    const auto U_i = U_view.read_tensor(i);
    const auto U_j_1 = U_view.read_tensor(j_1);
    const auto U_j_2 = U_view.read_tensor(j_2);

    const auto flux_i = system_view.flux_contribution(pv, ipv, i, U_i);
    const auto flux_j_1 = system_view.flux_contribution(pv, ipv, &j_1, U_j_1);
    const auto flux_j_2 = system_view.flux_contribution(pv, ipv, &j_2, U_j_2);

    /* The view is stateful, work on a copy: */
    auto view = indicator_view;
    view.reset(pv, i, U_i, flux_i);
    view.accumulate(pv, &j_1, U_j_1, flux_j_1, c_ij_1);
    view.accumulate(pv, &j_2, U_j_2, flux_j_2, c_ij_2);

    dealii::Tensor<1, n_results, double> result;
    result[0] = view.evc_factor();
    result[1] = view.alpha(hd_i);
    return result;
  });
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::setprecision(10);
  std::cout << std::scientific;

  ScalarConservation::HyperbolicSystem hyperbolic_system;
  ScalarConservation::Indicator<double> indicator(hyperbolic_system);

  /* Exercise the parse_parameters_call_back() update path: */

  std::stringstream parameters;
  parameters << "subsection HyperbolicSystem\n"
             << "set flux = function\n"
             << "subsection function\n"
             << "set expression = 0.5*u*u;u*u*u/3\n"
             << "set derivative approximation delta = 1.0e-4\n"
             << "end\n"
             << "end\n"
             << "subsection Indicator\n"
             << "set evc factor = 0.75\n"
             << "end" << std::endl;
  dealii::ParameterAcceptor::initialize(parameters);

  using SystemView =
      ScalarConservation::HyperbolicSystemView<dim, double, HostSpace>;
  const auto system_view = hyperbolic_system.view<dim, double, HostSpace>();

  auto U = create_vector(n_states, problem_dimension);
  auto precomputed = create_vector(n_states, SystemView::n_precomputed_values);
  auto initial_precomputed =
      create_vector(n_states, SystemView::n_initial_precomputed_values);

  /*
   * Fill states and precomputed values on the host space. The flux and
   * its gradient are computed by calling into the selected flux, which is
   * only possible on the host:
   */

  {
    const auto U_view = U.view<problem_dimension>();
    const auto precomputed_view =
        precomputed.view<SystemView::n_precomputed_values>();

    for (unsigned int i = 0; i < n_states; ++i) {
      typename SystemView::state_type U_i;
      U_i[0] = -1.0 + 0.35 * i * (i - 4.);
      U_view.write_tensor(U_i, i);

      const auto u_i = system_view.state(U_i);
      const auto f_i = system_view.flux_function(u_i);
      const auto df_i = system_view.flux_gradient_function(u_i);

      typename SystemView::precomputed_type prec_i;
      for (unsigned int d = 0; d < dim; ++d) {
        prec_i[d] = f_i[d];
        prec_i[dim + d] = df_i[d];
      }
      precomputed_view.write_tensor(prec_i, i);
    }
  }

  const auto host = compute_quantities<HostSpace>(
      hyperbolic_system, indicator, U, precomputed, initial_precomputed);
  const auto device = compute_quantities<DefaultSpace>(
      hyperbolic_system, indicator, U, precomputed, initial_precomputed);

  std::cout << "Indicator quantities for " << n_states << " states:\n";
  print_quantities(quantities, host, device);
}
