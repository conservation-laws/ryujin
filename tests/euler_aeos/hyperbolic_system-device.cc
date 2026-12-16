//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/euler_aeos/hyperbolic_system.h>

#include "../device_test.h"

//
// Test that the HyperbolicSystemView can be used on the device memory
// space: We compute all runtime parameters and derived quantities of the
// view on the host and on the default memory space and print both results.
//
// We select a noble abel stiffened gas equation of state with a nonzero
// covolume, reference pressure, and reference specific internal energy so
// that all interpolatory NASG parameters enter the computation.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 2 + dim;
constexpr unsigned int n_states = 8;

constexpr const char *constant_names[]{"reference_density",
                                       "vacuum_state_relaxation_small",
                                       "vacuum_state_relaxation_large",
                                       "compute_strict_bounds",
                                       "eos_covolume_constant",
                                       "eos_interpolation_pinfty",
                                       "eos_interpolation_q"};
constexpr unsigned int n_constants = std::size(constant_names);

constexpr Quantity quantities[]{
    {"density", 1},
    {"filter_vacuum_density", 1},
    {"momentum", dim},
    {"total_energy", 1},
    {"internal_energy", 1},
    {"internal_energy_derivative", problem_dimension},
    {"surrogate_specific_entropy", 1},
    {"surrogate_harten_entropy", 1},
    {"surrogate_harten_entropy_derivative", problem_dimension},
    {"surrogate_gamma", 1},
    {"surrogate_pressure", 1},
    {"surrogate_speed_of_sound", 1},
    {"is_admissible", 1},
    {"f", problem_dimension * dim},
    {"flux_divergence", problem_dimension},
    {"to_primitive_state", problem_dimension},
    {"from_primitive_state", problem_dimension},
    {"apply_galilei_transform", problem_dimension},
    {"prescribe_riemann_characteristic<1>", problem_dimension},
    {"prescribe_riemann_characteristic<2>", problem_dimension},
};
constexpr unsigned int n_results = n_entries(quantities);


/*
 * Runtime parameters and cached equation of state parameters. These do not
 * depend on a state and are thus computed separately:
 */
template <typename MemorySpace>
auto compute_constants(const EulerAEOS::HyperbolicSystem &hyperbolic_system)
{
  const auto view = hyperbolic_system.view<dim, double, MemorySpace>();

  return evaluate<MemorySpace>(1, [=](const unsigned int) {
    dealii::Tensor<1, n_constants, double> result;
    unsigned int k = 0;

    append(result, k, view.reference_density());
    append(result, k, view.vacuum_state_relaxation_small());
    append(result, k, view.vacuum_state_relaxation_large());
    append(result, k, view.compute_strict_bounds() ? 1. : 0.);
    append(result, k, view.eos_covolume_constant());
    append(result, k, view.eos_interpolation_pinfty());
    append(result, k, view.eos_interpolation_q());

    Assert(k == n_constants, dealii::ExcInternalError());
    return result;
  })[0];
}


template <typename MemorySpace>
auto compute_quantities(const EulerAEOS::HyperbolicSystem &hyperbolic_system,
                        MultiComponentVector<double> &U,
                        MultiComponentVector<double> &precomputed,
                        MultiComponentVector<double> &initial_precomputed)
{
  using View = EulerAEOS::HyperbolicSystemView<dim, double, MemorySpace>;
  using state_type = typename View::state_type;
  using precomputed_type = typename View::precomputed_type;

  const auto view = hyperbolic_system.view<dim, double, MemorySpace>();

  U.move_to_memory_space<MemorySpace>();
  precomputed.move_to_memory_space<MemorySpace>();
  initial_precomputed.move_to_memory_space<MemorySpace>();

  const auto U_view = U.view<problem_dimension, MemorySpace>();
  const typename View::PrecomputedVectorView pv =
      precomputed.view<View::n_precomputed_values, MemorySpace>();
  const typename View::InitialPrecomputedVectorView ipv =
      initial_precomputed
          .view<View::n_initial_precomputed_values, MemorySpace>();

  /*
   * A second state with its pressure, a normal, and a c_ij used for the
   * computations below. The pressure has to be computed with the equation
   * of state oracle on the host:
   */

  const auto host_view = hyperbolic_system.view<dim, double, HostSpace>();

  state_type primitive_bar;
  primitive_bar[0] = 1.4;
  primitive_bar[1] = 0.3;
  primitive_bar[2] = -0.2;
  primitive_bar[3] = 1.0;
  const auto U_bar = host_view.from_primitive_state(primitive_bar);
  const auto rho_bar = host_view.density(U_bar);
  const double p_bar = host_view.eos_pressure(
      rho_bar, host_view.internal_energy(U_bar) / rho_bar);

  dealii::Tensor<1, dim, double> normal;
  normal[0] = 0.6;
  normal[1] = -0.8;

  dealii::Tensor<1, dim, double> c_ij;
  c_ij[0] = 0.25;
  c_ij[1] = 0.5;

  return evaluate<MemorySpace>(n_states, [=](const unsigned int i) {
    const auto U = U_view.read_tensor(i);
    const auto &[p, gamma_min, s, eta] =
        pv.template read_tensor<double, precomputed_type>(i);

    dealii::Tensor<1, n_results, double> result;
    unsigned int k = 0;

    append(result, k, view.density(U));
    append(result, k, view.filter_vacuum_density(view.density(U)));
    append(result, k, view.momentum(U));
    append(result, k, view.total_energy(U));
    append(result, k, view.internal_energy(U));
    append(result, k, view.internal_energy_derivative(U));
    append(result, k, view.surrogate_specific_entropy(U, gamma_min));
    append(result, k, view.surrogate_harten_entropy(U, gamma_min));
    append(
        result, k, view.surrogate_harten_entropy_derivative(U, eta, gamma_min));

    const auto gamma = view.surrogate_gamma(U, p);
    append(result, k, gamma);
    append(result, k, view.surrogate_pressure(U, gamma));
    append(result, k, view.surrogate_speed_of_sound(U, gamma));

    append(result, k, view.is_admissible(U) ? 1. : 0.);
    append(result, k, view.f(U, p));

    {
      /* Exercise both flux_contribution() variants: */
      const auto flux_i = view.flux_contribution(pv, ipv, i, U);
      const auto flux_j = view.flux_contribution(pv, ipv, &i, U_bar);
      append(result, k, view.flux_divergence(flux_i, flux_j, c_ij));
    }

    const auto primitive_state = view.to_primitive_state(U);
    append(result, k, primitive_state);
    append(result, k, view.from_primitive_state(primitive_state));

    /* Rotate the momentum vector by 90 degrees: */
    const auto rotate = [](const auto &momentum) {
      auto rotated = momentum;
      rotated[0] = -momentum[1];
      rotated[1] = momentum[0];
      return rotated;
    };
    append(result, k, view.apply_galilei_transform(U, rotate));

    append(result,
           k,
           view.template prescribe_riemann_characteristic<1>(
               U, p, U_bar, p_bar, normal));
    append(result,
           k,
           view.template prescribe_riemann_characteristic<2>(
               U_bar, p_bar, U, p, normal));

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

  /* Exercise the parse_parameters_call_back() update path: */

  std::stringstream parameters;
  parameters << "subsection HyperbolicSystem\n"
             << "set equation of state = noble abel stiffened gas\n"
             << "subsection noble abel stiffened gas\n"
             << "set covolume b = 0.1\n"
             << "set reference pressure = 0.5\n"
             << "set reference specific internal energy = 0.1\n"
             << "end\n"
             << "end" << std::endl;
  dealii::ParameterAcceptor::initialize(parameters);

  using View = EulerAEOS::HyperbolicSystemView<dim, double, HostSpace>;
  const auto view = hyperbolic_system.view<dim, double, HostSpace>();

  auto U = create_vector(n_states, problem_dimension);
  auto precomputed = create_vector(n_states, View::n_precomputed_values);
  /* Note: the Euler equations have no precomputed initial values. */
  auto initial_precomputed =
      create_vector(n_states, View::n_initial_precomputed_values);

  /*
   * Fill states and precomputed values on the host space. The pressure
   * has to be computed with the equation of state oracle on the host:
   */

  {
    const auto U_view = U.view<problem_dimension>();
    const auto precomputed_view =
        precomputed.view<View::n_precomputed_values>();

    for (unsigned int i = 0; i < n_states; ++i) {
      typename View::state_type primitive;
      primitive[0] = 1. + 0.125 * i;
      primitive[1] = 0.1 * i;
      primitive[2] = -0.05 * i;
      primitive[3] = 1. + 0.25 * i;
      const auto U_i = view.from_primitive_state(primitive);
      U_view.write_tensor(U_i, i);

      const auto rho_i = view.density(U_i);
      const auto e_i = view.internal_energy(U_i) / rho_i;
      const auto p_i = view.eos_pressure(rho_i, e_i);
      const auto gamma_i = view.surrogate_gamma(U_i, p_i);

      const typename View::precomputed_type prec_i{
          p_i,
          gamma_i,
          view.surrogate_specific_entropy(U_i, gamma_i),
          view.surrogate_harten_entropy(U_i, gamma_i)};
      precomputed_view.write_tensor(prec_i, i);
    }
  }

  const auto host_constants = compute_constants<HostSpace>(hyperbolic_system);
  const auto device_constants =
      compute_constants<DefaultSpace>(hyperbolic_system);

  const auto host = compute_quantities<HostSpace>(
      hyperbolic_system, U, precomputed, initial_precomputed);
  const auto device = compute_quantities<DefaultSpace>(
      hyperbolic_system, U, precomputed, initial_precomputed);

  std::cout << "Runtime parameters and cached equation of state parameters:"
            << "\n\n";
  print_constants(constant_names, host_constants, device_constants);

  std::cout << "\nDerived quantities for " << n_states << " states:\n";
  print_quantities(quantities, host, device);
}
