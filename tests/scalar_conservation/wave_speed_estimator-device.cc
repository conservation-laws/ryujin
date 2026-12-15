//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/scalar_conservation/wave_speed_estimator.h>

#include "../device_test.h"

//
// Test that the WaveSpeedEstimatorView can be used on the device memory
// space: We compute the maximal wave speed estimate for a set of state
// pairs on the host and on the default memory space and print both
// results.
//
// We set nondefault runtime parameters and test, both, the guaranteed upper
// bound and the greedy wavespeed estimate. The flux and its gradient are
// evaluated on the host and stored as precomputed values. Enforcing
// entropy inequalities for additional Krŭzkov entropies requires calling
// into the selected flux and is thus not available on the device memory
// space.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 1;
constexpr unsigned int n_states = 8;

constexpr Quantity quantities[]{
    {"use_greedy_wavespeed", 1},
    {"lambda_max", 1},
    {"lambda_max (precomputed values)", 1},
    {"use_greedy_wavespeed (greedy)", 1},
    {"lambda_max (greedy)", 1},
    {"lambda_max (greedy, precomputed values)", 1},
};
constexpr unsigned int n_results = n_entries(quantities);


template <typename MemorySpace>
auto compute_quantities(
    const ScalarConservation::HyperbolicSystem &hyperbolic_system,
    const ScalarConservation::WaveSpeedEstimator<double> &wave_speed_estimator,
    const ScalarConservation::WaveSpeedEstimator<double> &greedy_estimator,
    MultiComponentVector<double> &U,
    MultiComponentVector<double> &precomputed,
    MultiComponentVector<double> &initial_precomputed)
{
  using SystemView =
      ScalarConservation::HyperbolicSystemView<dim, double, MemorySpace>;
  using precomputed_type = typename SystemView::precomputed_type;

  const auto system_view = hyperbolic_system.view<dim, double, MemorySpace>();
  const auto wave_speed_estimator_view =
      wave_speed_estimator.view<dim, double, MemorySpace>();
  const auto greedy_estimator_view =
      greedy_estimator.view<dim, double, MemorySpace>();

  U.move_to_memory_space<MemorySpace>();
  precomputed.move_to_memory_space<MemorySpace>();
  initial_precomputed.move_to_memory_space<MemorySpace>();

  const auto U_view = U.view<problem_dimension, MemorySpace>();
  const typename SystemView::PrecomputedVectorView pv =
      precomputed.view<SystemView::n_precomputed_values, MemorySpace>();
  const typename SystemView::InitialPrecomputedVectorView ipv =
      initial_precomputed
          .view<SystemView::n_initial_precomputed_values, MemorySpace>();

  /* A normal used for the computations below: */

  dealii::Tensor<1, dim, double> normal;
  normal[0] = 0.6;
  normal[1] = -0.8;

  return evaluate<MemorySpace>(n_states, [=](const unsigned int i) {
    const unsigned int j = (i + 3) % n_states;
    const auto U_i = U_view.read_tensor(i);
    const auto U_j = U_view.read_tensor(j);

    const auto u_i = system_view.state(U_i);
    const auto u_j = system_view.state(U_j);
    const auto prec_i = pv.template read_tensor<double, precomputed_type>(i);
    const auto prec_j = pv.template read_tensor<double, precomputed_type>(&j);

    dealii::Tensor<1, n_results, double> result;
    unsigned int k = 0;

    for (const auto &view :
         {wave_speed_estimator_view, greedy_estimator_view}) {
      append(result, k, view.use_greedy_wavespeed() ? 1. : 0.);

      const auto flux_i = system_view.flux_contribution(pv, ipv, i, U_i);
      const auto flux_j = system_view.flux_contribution(pv, ipv, &j, U_j);
      append(
          result, k, view.compute(pv, i, &j, U_i, U_j, flux_i, flux_j, normal));

      /* Exercise the variant taking precomputed values directly: */
      append(result, k, view.compute(u_i, u_j, prec_i, prec_j, normal));
    }

    Assert(k == n_results, dealii::ExcInternalError());
    return result;
  });
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::setprecision(10);
  std::cout << std::scientific;

  ScalarConservation::HyperbolicSystem hyperbolic_system;
  ScalarConservation::WaveSpeedEstimator<double> wave_speed_estimator(
      hyperbolic_system);
  ScalarConservation::WaveSpeedEstimator<double> greedy_estimator(
      hyperbolic_system, "/GreedyWaveSpeedEstimator");

  /* Exercise the parse_parameters_call_back() update path: */

  std::stringstream parameters;
  parameters << "subsection HyperbolicSystem\n"
             << "set flux = function\n"
             << "subsection function\n"
             << "set expression = 0.5*u*u;u*u*u/3\n"
             << "set derivative approximation delta = 1.0e-4\n"
             << "end\n"
             << "end\n"
             << "subsection GreedyWaveSpeedEstimator\n"
             << "set use greedy wavespeed = true\n"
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

  const auto host = compute_quantities<HostSpace>(hyperbolic_system,
                                                  wave_speed_estimator,
                                                  greedy_estimator,
                                                  U,
                                                  precomputed,
                                                  initial_precomputed);
  const auto device = compute_quantities<DefaultSpace>(hyperbolic_system,
                                                       wave_speed_estimator,
                                                       greedy_estimator,
                                                       U,
                                                       precomputed,
                                                       initial_precomputed);

  std::cout << "Wave speed estimates for " << n_states << " states:\n";
  print_quantities(quantities, host, device);
}
