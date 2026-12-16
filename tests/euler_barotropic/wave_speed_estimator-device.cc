//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/euler_barotropic/wave_speed_estimator.h>

#include "../device_test.h"

//
// Test that the WaveSpeedEstimatorView can be used on the device memory
// space: We compute the maximal wave speed estimate for a set of state
// pairs on the host and on the default memory space and print both
// results.
//
// We run the test with an isentropic and an isothermal equation of state.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 1 + dim;
constexpr unsigned int n_states = 8;

constexpr Quantity quantities[]{{"lambda_max", 1},
                                {"lambda_max (riemann data)", 1}};
constexpr unsigned int n_results = n_entries(quantities);


template <typename MemorySpace>
auto compute_quantities(
    const EulerBarotropic::HyperbolicSystem &hyperbolic_system,
    const EulerBarotropic::WaveSpeedEstimator<double> &wave_speed_estimator,
    MultiComponentVector<double> &U,
    MultiComponentVector<double> &precomputed,
    MultiComponentVector<double> &initial_precomputed)
{
  using SystemView =
      EulerBarotropic::HyperbolicSystemView<dim, double, MemorySpace>;
  using View =
      EulerBarotropic::WaveSpeedEstimatorView<dim, double, MemorySpace>;
  using primitive_type = typename View::primitive_type;
  using precomputed_type = typename View::precomputed_type;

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

    /* Exercise the compute() variant taking Riemann data directly: */

    const auto &[e_i, p_i, a_i] =
        pv.template read_tensor<double, precomputed_type>(i);
    const auto &[e_j, p_j, a_j] =
        pv.template read_tensor<double, precomputed_type>(&j);

    double u_i = 0.;
    double u_j = 0.;
    for (unsigned int d = 0; d < dim; ++d) {
      u_i += U_i[1 + d] / U_i[0] * normal[d];
      u_j += U_j[1 + d] / U_j[0] * normal[d];
    }

    result[1] = wave_speed_estimator_view.compute(primitive_type{u_i, a_i},
                                                  primitive_type{u_j, a_j});
    return result;
  });
}


void run(
    const EulerBarotropic::HyperbolicSystem &hyperbolic_system,
    const EulerBarotropic::WaveSpeedEstimator<double> &wave_speed_estimator)
{
  using SystemView =
      EulerBarotropic::HyperbolicSystemView<dim, double, HostSpace>;
  const auto system_view = hyperbolic_system.view<dim, double, HostSpace>();

  auto U = create_vector(n_states, problem_dimension);
  auto precomputed = create_vector(n_states, SystemView::n_precomputed_values);
  auto initial_precomputed =
      create_vector(n_states, SystemView::n_initial_precomputed_values);

  /*
   * Fill states and precomputed values on the host space. The specific
   * internal energy, pressure, and speed of sound have to be computed with
   * the equation of state oracle on the host:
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
      const auto U_i = system_view.from_primitive_state(primitive);
      U_view.write_tensor(U_i, i);

      const auto rho_i = system_view.density(U_i);
      const typename SystemView::precomputed_type prec_i{
          system_view.beos_specific_internal_energy(rho_i),
          system_view.beos_pressure(rho_i),
          system_view.beos_speed_of_sound(rho_i)};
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


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::setprecision(10);
  std::cout << std::scientific;

  EulerBarotropic::HyperbolicSystem hyperbolic_system;
  EulerBarotropic::WaveSpeedEstimator<double> wave_speed_estimator(
      hyperbolic_system);

  /* Exercise the parse_parameters_call_back() update path: */

  for (const std::string eos : {"isentropic", "isothermal"}) {
    std::stringstream parameters;
    parameters << "subsection HyperbolicSystem\n"
               << "set barotropic equation of state = " << eos << "\n"
               << "subsection isentropic\n"
               << "set k = 1.5\n"
               << "set gamma = 1.6\n"
               << "end\n"
               << "end" << std::endl;
    dealii::ParameterAcceptor::initialize(parameters);

    std::cout << "\nbarotropic equation of state = " << eos << "\n\n";
    run(hyperbolic_system, wave_speed_estimator);
  }
}
