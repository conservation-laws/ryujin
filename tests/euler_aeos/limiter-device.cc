//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/euler_aeos/limiter.h>

#include "../device_test.h"

//
// Test that the LimiterView can be used on the device memory space: We
// compute bounds (projection_bounds_from_state(), combine_bounds(),
// fully_relax_bounds(), and the stencil-based reset(), accumulate(),
// bounds()) and run the convex limiter limit() over a set of states on the
// host and on the default memory space and print both results.
//
// We select a noble abel stiffened gas equation of state with a nonzero
// covolume, reference pressure, and reference specific internal energy so
// that all interpolatory NASG parameters enter the computation.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 2 + dim;
constexpr unsigned int n_states = 8;

constexpr const char *constant_names[]{"iterations",
                                       "newton_tolerance",
                                       "newton_max_iterations",
                                       "relaxation_factor"};
constexpr unsigned int n_constants = std::size(constant_names);

constexpr Quantity quantities[]{
    {"projection_bounds_from_state", 4},
    {"combine_bounds", 4},
    {"fully_relax_bounds", 4},
    {"bounds", 4},
    {"limit", 2},
};
constexpr unsigned int n_results = n_entries(quantities);


/*
 * Runtime parameters. These do not depend on a state and are thus computed
 * separately:
 */
template <typename MemorySpace>
auto compute_constants(const EulerAEOS::Limiter<double> &limiter)
{
  const auto view = limiter.view<dim, double, MemorySpace>();

  return evaluate<MemorySpace>(1, [=](const unsigned int) {
    dealii::Tensor<1, n_constants, double> result;
    result[0] = view.iterations();
    result[1] = view.newton_tolerance();
    result[2] = view.newton_max_iterations();
    result[3] = view.relaxation_factor();
    return result;
  })[0];
}


template <typename MemorySpace>
auto compute_quantities(const EulerAEOS::HyperbolicSystem &hyperbolic_system,
                        const EulerAEOS::Limiter<double> &limiter,
                        MultiComponentVector<double> &U,
                        MultiComponentVector<double> &precomputed,
                        MultiComponentVector<double> &initial_precomputed)
{
  using SystemView = EulerAEOS::HyperbolicSystemView<dim, double, MemorySpace>;
  using state_type = typename SystemView::state_type;

  const auto system_view = hyperbolic_system.view<dim, double, MemorySpace>();
  const auto limiter_view = limiter.view<dim, double, MemorySpace>();

  U.move_to_memory_space<MemorySpace>();
  precomputed.move_to_memory_space<MemorySpace>();
  initial_precomputed.move_to_memory_space<MemorySpace>();

  const auto U_view = U.view<problem_dimension, MemorySpace>();
  const typename SystemView::PrecomputedVectorView pv =
      precomputed.view<SystemView::n_precomputed_values, MemorySpace>();
  const typename SystemView::InitialPrecomputedVectorView ipv =
      initial_precomputed
          .view<SystemView::n_initial_precomputed_values, MemorySpace>();

  /* Two scaled c_ij vectors and a scaled measure used for the stencil: */

  dealii::Tensor<1, dim, double> scaled_c_ij_1;
  scaled_c_ij_1[0] = 0.25;
  scaled_c_ij_1[1] = 0.5;

  dealii::Tensor<1, dim, double> scaled_c_ij_2;
  scaled_c_ij_2[0] = -0.5;
  scaled_c_ij_2[1] = 0.125;

  const double hd_i = 0.01;

  return evaluate<MemorySpace>(n_states, [=](const unsigned int i) {
    const unsigned int j_1 = (i + 1) % n_states;
    const unsigned int j_2 = (i + 7) % n_states;
    const auto U_i = U_view.read_tensor(i);
    const auto U_j_1 = U_view.read_tensor(j_1);
    const auto U_j_2 = U_view.read_tensor(j_2);

    dealii::Tensor<1, n_results, double> result;
    unsigned int k = 0;

    const auto projection_bounds_i =
        limiter_view.projection_bounds_from_state(pv, i, U_i);
    append(result, k, projection_bounds_i);

    const auto projection_bounds_j =
        limiter_view.projection_bounds_from_state(pv, j_1, U_j_1);
    const auto combined_bounds =
        limiter_view.combine_bounds(projection_bounds_i, projection_bounds_j);
    append(result, k, combined_bounds);

    append(result, k, limiter_view.fully_relax_bounds(combined_bounds, hd_i));

    /* The view is stateful, work on a copy: */
    auto view = limiter_view;

    const state_type affine_shift; /* zero vector */
    const auto flux_i = system_view.flux_contribution(pv, ipv, i, U_i);
    const auto flux_j_1 = system_view.flux_contribution(pv, ipv, &j_1, U_j_1);
    const auto flux_j_2 = system_view.flux_contribution(pv, ipv, &j_2, U_j_2);

    view.reset(pv, i, U_i, flux_i);
    view.accumulate(pv, &j_1, U_j_1, flux_j_1, scaled_c_ij_1, affine_shift);
    view.accumulate(pv, &j_2, U_j_2, flux_j_2, scaled_c_ij_2, affine_shift);
    append(result, k, view.bounds(hd_i));

    /* Limit against strict bounds so that the quadratic Newton iterates: */
    const state_type P = 8. * (U_j_1 - U_i) + 4. * (U_j_2 - U_i);
    const auto [t_l, success] = view.limit(combined_bounds, U_i, P);
    append(result, k, t_l);
    append(result, k, success ? 1. : 0.);

    Assert(k == n_results, dealii::ExcInternalError());
    return result;
  });
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::setprecision(10);
  std::cout << std::scientific;

  EulerAEOS::HyperbolicSystem hyperbolic_system;
  EulerAEOS::Limiter<double> limiter(hyperbolic_system);

  /* Exercise the parse_parameters_call_back() update path: */

  std::stringstream parameters;
  parameters << "subsection HyperbolicSystem\n"
             << "set equation of state = noble abel stiffened gas\n"
             << "subsection noble abel stiffened gas\n"
             << "set covolume b = 0.1\n"
             << "set reference pressure = 0.5\n"
             << "set reference specific internal energy = 0.1\n"
             << "end\n"
             << "end\n"
             << "subsection Limiter\n"
             << "set relaxation factor = 2.0\n"
             << "end" << std::endl;
  dealii::ParameterAcceptor::initialize(parameters);

  using SystemView = EulerAEOS::HyperbolicSystemView<dim, double, HostSpace>;
  const auto system_view = hyperbolic_system.view<dim, double, HostSpace>();

  auto U = create_vector(n_states, problem_dimension);
  auto precomputed = create_vector(n_states, SystemView::n_precomputed_values);
  /* Note: the Euler equations have no precomputed initial values. */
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

  const auto host_constants = compute_constants<HostSpace>(limiter);
  const auto device_constants = compute_constants<DefaultSpace>(limiter);

  const auto host = compute_quantities<HostSpace>(
      hyperbolic_system, limiter, U, precomputed, initial_precomputed);
  const auto device = compute_quantities<DefaultSpace>(
      hyperbolic_system, limiter, U, precomputed, initial_precomputed);

  std::cout << "Runtime parameters:\n\n";
  print_constants(constant_names, host_constants, device_constants);

  std::cout << "\nLimiter quantities for " << n_states << " states:\n";
  print_quantities(quantities, host, device);
}
