//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/euler_aeos/wave_speed_estimator.h>

#include "../device_test.h"

//
// Test that the WaveSpeedEstimatorView can be used on the device memory
// space: We compute the maximal wave speed estimate for a set of state
// pairs on the host and on the default memory space and print both
// results. We set a nonzero number of Newton iterations so that the test
// exercises the full quadratic Newton solver.
//
// We select a van der Waals equation of state with a nonzero covolume so
// that the surrogate gamma varies from state to state. We run the test with
// strict and with non-strict bounds, which only differ for varying gamma.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 2 + dim;
constexpr unsigned int n_states = 8;

constexpr const char *constant_names[]{"newton_tolerance",
                                       "newton_max_iterations"};
constexpr unsigned int n_constants = std::size(constant_names);

constexpr Quantity quantities[]{{"lambda_max", 1}};
constexpr unsigned int n_results = n_entries(quantities);


/*
 * Runtime parameters of the Riemann solver. These do not depend on a state
 * and are thus computed separately:
 */
template <typename MemorySpace>
auto compute_constants(
    const EulerAEOS::NASGRiemannSolver<double> &riemann_solver)
{
  const auto view = riemann_solver.view<double, MemorySpace>();

  return evaluate<MemorySpace>(1, [=](const unsigned int) {
    dealii::Tensor<1, n_constants, double> result;
    result[0] = view.newton_tolerance();
    result[1] = view.newton_max_iterations();
    return result;
  })[0];
}


template <typename MemorySpace>
auto compute_quantities(
    const EulerAEOS::HyperbolicSystem &hyperbolic_system,
    const EulerAEOS::WaveSpeedEstimator<double> &wave_speed_estimator,
    MultiComponentVector<double> &U,
    MultiComponentVector<double> &precomputed,
    MultiComponentVector<double> &initial_precomputed)
{
  using SystemView = EulerAEOS::HyperbolicSystemView<dim, double, MemorySpace>;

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
    return result;
  });
}


void run(const EulerAEOS::HyperbolicSystem &hyperbolic_system,
         const EulerAEOS::WaveSpeedEstimator<double> &wave_speed_estimator,
         const EulerAEOS::NASGRiemannSolver<double> &riemann_solver)
{
  using SystemView = EulerAEOS::HyperbolicSystemView<dim, double, HostSpace>;
  const auto system_view = hyperbolic_system.view<dim, double, HostSpace>();

  auto U = create_vector(n_states, problem_dimension);
  auto precomputed = create_vector(n_states, SystemView::n_precomputed_values);
  auto initial_precomputed =
      create_vector(n_states, SystemView::n_initial_precomputed_values);

  /*
   * Fill states and precomputed values on the host space. The pressure
   * has to be computed with the equation of state oracle on the host:
   */

  {
    const auto U_view = U.view<problem_dimension>();
    const auto precomputed_view =
        precomputed.view<SystemView::n_precomputed_values>();

    for (unsigned int i = 0; i < n_states; ++i) {
      typename SystemView::state_type primitive;
      primitive[0] = 1. + 0.125 * i;
      primitive[1] = 0.1 * i;
      primitive[2] = -0.05 * i;
      primitive[3] = 1. + 0.25 * i;
      const auto U_i = system_view.from_primitive_state(primitive);
      U_view.write_tensor(U_i, i);

      const auto rho_i = system_view.density(U_i);
      const auto e_i = system_view.internal_energy(U_i) / rho_i;
      const auto p_i = system_view.eos_pressure(rho_i, e_i);
      const auto gamma_i = system_view.surrogate_gamma(U_i, p_i);

      const typename SystemView::precomputed_type prec_i{
          p_i,
          gamma_i,
          system_view.surrogate_specific_entropy(U_i, gamma_i),
          system_view.surrogate_harten_entropy(U_i, gamma_i)};
      precomputed_view.write_tensor(prec_i, i);
    }
  }

  const auto host_constants = compute_constants<HostSpace>(riemann_solver);
  const auto device_constants = compute_constants<DefaultSpace>(riemann_solver);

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

  std::cout << "Runtime parameters:\n\n";
  print_constants(constant_names, host_constants, device_constants);

  std::cout << "\nlambda_max for " << n_states << " states:\n";
  print_quantities(quantities, host, device);
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::setprecision(10);
  std::cout << std::scientific;

  EulerAEOS::HyperbolicSystem hyperbolic_system;
  EulerAEOS::WaveSpeedEstimator<double> wave_speed_estimator(hyperbolic_system);
  EulerAEOS::NASGRiemannSolver<double> riemann_solver("/RiemannSolver");

  /*
   * Exercise the parse_parameters_call_back() update path and enable the
   * quadratic Newton solver:
   */

  for (const bool strict : {true, false}) {
    std::stringstream parameters;
    parameters << "subsection HyperbolicSystem\n"
               << "set equation of state = van der waals\n"
               << "set compute strict bounds = " << (strict ? "true" : "false")
               << "\n"
               << "subsection van der waals\n"
               << "set covolume b = 0.1\n"
               << "set vdw a = 0.1\n"
               << "end\n"
               << "end\n"
               << "subsection WaveSpeedEstimator\n"
               << "set newton max iterations = 2\n"
               << "end\n"
               << "subsection RiemannSolver\n"
               << "set newton max iterations = 2\n"
               << "end" << std::endl;
    dealii::ParameterAcceptor::initialize(parameters);

    std::cout << "\ncompute strict bounds = " << (strict ? "true" : "false")
              << "\n\n";
    run(hyperbolic_system, wave_speed_estimator, riemann_solver);
  }
}
