//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/euler_barotropic/hyperbolic_system.h>

#include "../device_test.h"

//
// Test that the HyperbolicSystemView can be used on the device memory
// space: We compute all runtime parameters and derived quantities of the
// view on the host and on the default memory space and print both results.
//
// We select an isentropic equation of state and set nondefault runtime
// parameters so that the parse_parameters_call_back() update path is
// exercised.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 1 + dim;
constexpr unsigned int n_states = 8;

constexpr const char *constant_names[]{"reference_density",
                                       "vacuum_state_relaxation_small",
                                       "vacuum_state_relaxation_large"};
constexpr unsigned int n_constants = std::size(constant_names);

constexpr Quantity quantities[]{
    {"density", 1},
    {"filter_vacuum_density", 1},
    {"momentum", dim},
    {"mathematical_entropy", 1},
    {"mathematical_entropy_derivative", problem_dimension},
    {"is_admissible", 1},
    {"f", problem_dimension * dim},
    {"flux_divergence", problem_dimension},
    {"to_primitive_state", problem_dimension},
    {"from_primitive_state", problem_dimension},
    {"from_initial_state", problem_dimension},
    {"apply_galilei_transform", problem_dimension},
};
constexpr unsigned int n_results = n_entries(quantities);


/*
 * Runtime parameters. These do not depend on a state and are thus computed
 * separately:
 */
template <typename MemorySpace>
auto compute_constants(
    const EulerBarotropic::HyperbolicSystem &hyperbolic_system)
{
  const auto view = hyperbolic_system.view<dim, double, MemorySpace>();

  return evaluate<MemorySpace>(1, [=](const unsigned int) {
    dealii::Tensor<1, n_constants, double> result;
    unsigned int k = 0;

    append(result, k, view.reference_density());
    append(result, k, view.vacuum_state_relaxation_small());
    append(result, k, view.vacuum_state_relaxation_large());

    Assert(k == n_constants, dealii::ExcInternalError());
    return result;
  })[0];
}


template <typename MemorySpace>
auto compute_quantities(
    const EulerBarotropic::HyperbolicSystem &hyperbolic_system,
    MultiComponentVector<double> &U,
    MultiComponentVector<double> &precomputed,
    MultiComponentVector<double> &initial_precomputed)
{
  using View = EulerBarotropic::HyperbolicSystemView<dim, double, MemorySpace>;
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

  /* A second state and a c_ij used for the computations below: */

  state_type primitive_bar;
  primitive_bar[0] = 1.4;
  primitive_bar[1] = 0.3;
  primitive_bar[2] = -0.2;
  const auto U_bar = view.from_primitive_state(primitive_bar);

  dealii::Tensor<1, dim, double> c_ij;
  c_ij[0] = 0.25;
  c_ij[1] = 0.5;

  return evaluate<MemorySpace>(n_states, [=](const unsigned int i) {
    const auto U = U_view.read_tensor(i);
    const auto &[e, p, a] =
        pv.template read_tensor<double, precomputed_type>(i);

    dealii::Tensor<1, n_results, double> result;
    unsigned int k = 0;

    append(result, k, view.density(U));
    append(result, k, view.filter_vacuum_density(view.density(U)));
    append(result, k, view.momentum(U));
    append(result, k, view.mathematical_entropy(U, e));
    append(result, k, view.mathematical_entropy_derivative(U, e, p));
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

    {
      /* This also exercises expand_state(): */
      dealii::Tensor<1, 2, double> initial_state;
      initial_state[0] = primitive_state[0];
      initial_state[1] = primitive_state[1];
      append(result, k, view.from_initial_state(initial_state));
    }

    /* Rotate the momentum vector by 90 degrees: */
    const auto rotate = [](const auto &momentum) {
      auto rotated = momentum;
      rotated[0] = -momentum[1];
      rotated[1] = momentum[0];
      return rotated;
    };
    append(result, k, view.apply_galilei_transform(U, rotate));

    Assert(k == n_results, dealii::ExcInternalError());
    return result;
  });
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::setprecision(10);
  std::cout << std::scientific;

  EulerBarotropic::HyperbolicSystem hyperbolic_system;

  /* Exercise the parse_parameters_call_back() update path: */

  std::stringstream parameters;
  parameters << "subsection HyperbolicSystem\n"
             << "set barotropic equation of state = isentropic\n"
             << "set reference density = 2.0\n"
             << "set vacuum state relaxation small = 50\n"
             << "set vacuum state relaxation large = 5000\n"
             << "subsection isentropic\n"
             << "set k = 1.5\n"
             << "set gamma = 1.6\n"
             << "end\n"
             << "end" << std::endl;
  dealii::ParameterAcceptor::initialize(parameters);

  using View = EulerBarotropic::HyperbolicSystemView<dim, double, HostSpace>;
  const auto view = hyperbolic_system.view<dim, double, HostSpace>();

  auto U = create_vector(n_states, problem_dimension);
  auto precomputed = create_vector(n_states, View::n_precomputed_values);
  /* Note: the equations have no precomputed initial values. */
  auto initial_precomputed =
      create_vector(n_states, View::n_initial_precomputed_values);

  /*
   * Fill states and precomputed values on the host space. The specific
   * internal energy, pressure, and speed of sound have to be computed with
   * the equation of state oracle on the host:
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
      const auto U_i = view.from_primitive_state(primitive);
      U_view.write_tensor(U_i, i);

      const auto rho_i = view.density(U_i);
      const typename View::precomputed_type prec_i{
          view.beos_specific_internal_energy(rho_i),
          view.beos_pressure(rho_i),
          view.beos_speed_of_sound(rho_i)};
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

  std::cout << "Barotropic equation of state: "
            << view.barotropic_equation_of_state() << "\n\n";

  std::cout << "Runtime parameters:\n\n";
  print_constants(constant_names, host_constants, device_constants);

  std::cout << "\nDerived quantities for " << n_states << " states:\n";
  print_quantities(quantities, host, device);
}
