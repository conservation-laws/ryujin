//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/shallow_water/wave_speed_estimator.h>

#include "../device_test.h"

//
// Test that the WaveSpeedEstimatorView can be used on the device memory
// space: We compute the maximal wave speed estimate for a set of state
// pairs on the host and on the default memory space and print both
// results.
//
// We set nondefault runtime parameters. The first state is a dry state.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 1 + dim;
constexpr unsigned int n_states = 8;

constexpr Quantity quantities[]{
    {"lambda_max", 1}, {"lambda_max (riemann data)", 1}, {"h_star", 1}};
constexpr unsigned int n_results = n_entries(quantities);


template <typename MemorySpace>
auto compute_quantities(
    const ShallowWater::HyperbolicSystem &hyperbolic_system,
    const ShallowWater::WaveSpeedEstimator<double> &wave_speed_estimator,
    MultiComponentVector<double> &U,
    MultiComponentVector<double> &precomputed,
    MultiComponentVector<double> &initial_precomputed)
{
  using SystemView =
      ShallowWater::HyperbolicSystemView<dim, double, MemorySpace>;
  using state_type = typename SystemView::state_type;
  using View = ShallowWater::WaveSpeedEstimatorView<dim, double, MemorySpace>;
  using primitive_type = typename View::primitive_type;

  const auto system_view = hyperbolic_system.view<dim, double, MemorySpace>();
  const auto wave_speed_estimator_view =
      wave_speed_estimator.view<dim, double, MemorySpace>();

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
    const auto flux_i = system_view.flux_contribution(pv, ipv, i, U_i);
    const auto flux_j = system_view.flux_contribution(pv, ipv, &j, U_j);

    dealii::Tensor<1, n_results, double> result;
    result[0] = wave_speed_estimator_view.compute(
        pv, i, &j, U_i, U_j, flux_i, flux_j, normal);

    /* Exercise the variants taking Riemann data directly: */
    const auto riemann_data = [&](const state_type &U) -> primitive_type {
      const double h = system_view.water_depth_sharp(U);
      const double u = system_view.momentum(U) * normal / h;
      const double a = std::sqrt(h * system_view.gravity());
      return {{h, u, a}};
    };

    const auto riemann_data_i = riemann_data(U_i);
    const auto riemann_data_j = riemann_data(U_j);

    result[1] =
        wave_speed_estimator_view.compute(riemann_data_i, riemann_data_j);
    result[2] = wave_speed_estimator_view.compute_h_star(riemann_data_i,
                                                         riemann_data_j);
    return result;
  });
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::setprecision(10);
  std::cout << std::scientific;

  ShallowWater::HyperbolicSystem hyperbolic_system;
  ShallowWater::WaveSpeedEstimator<double> wave_speed_estimator(
      hyperbolic_system);

  /* Exercise the parse_parameters_call_back() update path: */

  std::stringstream parameters;
  parameters << "subsection HyperbolicSystem\n"
             << "set gravity = 10.0\n"
             << "set reference water depth = 2.0\n"
             << "end" << std::endl;
  dealii::ParameterAcceptor::initialize(parameters);

  using SystemView = ShallowWater::HyperbolicSystemView<dim, double, HostSpace>;
  const auto system_view = hyperbolic_system.view<dim, double, HostSpace>();

  auto U = create_vector(n_states, problem_dimension);
  auto precomputed = create_vector(n_states, SystemView::n_precomputed_values);
  auto initial_precomputed =
      create_vector(n_states, SystemView::n_initial_precomputed_values);

  /*
   * Fill states and precomputed values on the host space. The first state
   * is a dry state:
   */

  {
    const auto U_view = U.view<problem_dimension>();
    const auto precomputed_view =
        precomputed.view<SystemView::n_precomputed_values>();

    for (unsigned int i = 0; i < n_states; ++i) {
      typename SystemView::state_type primitive;
      primitive[0] = 0.25 * i;
      primitive[1] = 0.8 * i;
      primitive[2] = -0.4 * i;
      const auto U_i = system_view.from_primitive_state(primitive);
      U_view.write_tensor(U_i, i);

      const typename SystemView::precomputed_type prec_i{
          system_view.mathematical_entropy(U_i),
          ryujin::pow(system_view.water_depth_sharp(U_i), 4. / 3.),
          system_view.manning_friction_factor(U_i)};
      precomputed_view.write_tensor(prec_i, i);
    }
  }

  const auto host = compute_quantities<HostSpace>(hyperbolic_system,
                                                  wave_speed_estimator,
                                                  U,
                                                  precomputed,
                                                  initial_precomputed);
  const auto device = compute_quantities<DefaultSpace>(hyperbolic_system,
                                                       wave_speed_estimator,
                                                       U,
                                                       precomputed,
                                                       initial_precomputed);

  std::cout << "Wave speed estimates for " << n_states << " states:\n";
  print_quantities(quantities, host, device);
}
