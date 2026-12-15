//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/euler/hyperbolic_system.h>

#include "../device_test.h"

//
// Test that the HyperbolicSystemView can be used on the device memory
// space: We compute all runtime parameters and derived quantities of the
// view on the host and on the default memory space and print both results.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 2 + dim;
constexpr unsigned int n_states = 8;

constexpr const char *constant_names[]{"gamma",
                                       "reference_density",
                                       "vacuum_state_relaxation_small",
                                       "vacuum_state_relaxation_large",
                                       "gamma_inverse",
                                       "gamma_plus_one_inverse",
                                       "gamma_minus_one_inverse",
                                       "gamma_minus_one_over_gamma_plus_one"};
constexpr unsigned int n_constants = std::size(constant_names);

constexpr Quantity quantities[]{
    {"density", 1},
    {"filter_vacuum_density", 1},
    {"momentum", dim},
    {"total_energy", 1},
    {"internal_energy", 1},
    {"internal_energy_derivative", problem_dimension},
    {"pressure", 1},
    {"speed_of_sound", 1},
    {"specific_entropy", 1},
    {"harten_entropy", 1},
    {"harten_entropy_derivative", problem_dimension},
    {"mathematical_entropy", 1},
    {"mathematical_entropy_derivative", problem_dimension},
    {"is_admissible", 1},
    {"f", problem_dimension * dim},
    {"flux_divergence", problem_dimension},
    {"to_primitive_state", problem_dimension},
    {"from_primitive_state", problem_dimension},
    {"from_initial_state", problem_dimension},
    {"apply_galilei_transform", problem_dimension},
    {"linearized_eigenvector<1>", 2 * problem_dimension},
    {"linearized_eigenvector<problem_dimension>", 2 * problem_dimension},
    {"prescribe_riemann_characteristic<1>", problem_dimension},
    {"prescribe_riemann_characteristic<2>", problem_dimension},
    {"apply_boundary_conditions<dirichlet>", problem_dimension},
    {"apply_boundary_conditions<dirichlet_momentum>", problem_dimension},
    {"apply_boundary_conditions<dirichlet_velocity>", problem_dimension},
    {"apply_boundary_conditions<slip>", problem_dimension},
    {"apply_boundary_conditions<no_slip>", problem_dimension},
    {"apply_boundary_conditions<dynamic>", problem_dimension},
};
constexpr unsigned int n_results = n_entries(quantities);


/*
 * Runtime parameters and cached inverses. These do not depend on a state
 * and are thus computed separately:
 */
template <typename MemorySpace>
auto compute_constants(const Euler::HyperbolicSystem &hyperbolic_system)
{
  const auto view = hyperbolic_system.view<dim, double, MemorySpace>();

  return evaluate<MemorySpace>(1, [=](const unsigned int) {
    dealii::Tensor<1, n_constants, double> result;
    unsigned int k = 0;

    append(result, k, view.gamma());
    append(result, k, view.reference_density());
    append(result, k, view.vacuum_state_relaxation_small());
    append(result, k, view.vacuum_state_relaxation_large());
    append(result, k, view.gamma_inverse());
    append(result, k, view.gamma_plus_one_inverse());
    append(result, k, view.gamma_minus_one_inverse());
    append(result, k, view.gamma_minus_one_over_gamma_plus_one());

    Assert(k == n_constants, dealii::ExcInternalError());
    return result;
  })[0];
}


template <typename MemorySpace>
auto compute_quantities(const Euler::HyperbolicSystem &hyperbolic_system,
                        MultiComponentVector<double> &U,
                        MultiComponentVector<double> &precomputed,
                        MultiComponentVector<double> &initial_precomputed)
{
  using View = Euler::HyperbolicSystemView<dim, double, MemorySpace>;
  using state_type = typename View::state_type;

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

  /* A second state, a normal, and a c_ij used for the computations below: */

  state_type primitive_bar;
  primitive_bar[0] = 1.4;
  primitive_bar[1] = 0.3;
  primitive_bar[2] = -0.2;
  primitive_bar[3] = 1.0;
  const auto U_bar = view.from_primitive_state(primitive_bar);

  dealii::Tensor<1, dim, double> normal;
  normal[0] = 0.6;
  normal[1] = -0.8;

  dealii::Tensor<1, dim, double> c_ij;
  c_ij[0] = 0.25;
  c_ij[1] = 0.5;

  return evaluate<MemorySpace>(n_states, [=](const unsigned int i) {
    const auto U = U_view.read_tensor(i);

    dealii::Tensor<1, n_results, double> result;
    unsigned int k = 0;

    append(result, k, view.density(U));
    append(result, k, view.filter_vacuum_density(view.density(U)));
    append(result, k, view.momentum(U));
    append(result, k, view.total_energy(U));
    append(result, k, view.internal_energy(U));
    append(result, k, view.internal_energy_derivative(U));
    append(result, k, view.pressure(U));
    append(result, k, view.speed_of_sound(U));
    append(result, k, view.specific_entropy(U));
    append(result, k, view.harten_entropy(U));
    append(result, k, view.harten_entropy_derivative(U));
    append(result, k, view.mathematical_entropy(U));
    append(result, k, view.mathematical_entropy_derivative(U));
    append(result, k, view.is_admissible(U) ? 1. : 0.);
    append(result, k, view.f(U));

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
      dealii::Tensor<1, 3, double> initial_state;
      initial_state[0] = primitive_state[0];
      initial_state[1] = primitive_state[1];
      initial_state[2] = primitive_state[dim + 1];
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

    append(result, k, view.template linearized_eigenvector<1>(U, normal));
    append(result,
           k,
           view.template linearized_eigenvector<problem_dimension>(U, normal));

    append(result,
           k,
           view.template prescribe_riemann_characteristic<1>(U, U_bar, normal));
    append(result,
           k,
           view.template prescribe_riemann_characteristic<2>(U_bar, U, normal));

    /*
     * Only iterate over boundary ids that are actually implemented in
     * apply_boundary_conditions().
     */
    constexpr dealii::types::boundary_id ids[]{Boundary::dirichlet,
                                               Boundary::dirichlet_momentum,
                                               Boundary::dirichlet_velocity,
                                               Boundary::slip,
                                               Boundary::no_slip,
                                               Boundary::dynamic};

    const auto dirichlet_data = [=]() { return U_bar; };
    for (const auto id : ids)
      append(result,
             k,
             view.apply_boundary_conditions(id, U, normal, dirichlet_data));

    Assert(k == n_results, dealii::ExcInternalError());
    return result;
  });
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::setprecision(10);
  std::cout << std::scientific;

  Euler::HyperbolicSystem hyperbolic_system;

  using View = Euler::HyperbolicSystemView<dim, double, HostSpace>;
  const auto view = hyperbolic_system.view<dim, double, HostSpace>();

  auto U = create_vector(n_states, problem_dimension);
  auto precomputed = create_vector(n_states, View::n_precomputed_values);
  /* Note: the Euler equations have no precomputed initial values. */
  auto initial_precomputed =
      create_vector(n_states, View::n_initial_precomputed_values);

  /* Fill states and precomputed values on the host space: */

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

      typename View::precomputed_type prec_i;
      prec_i[0] = view.specific_entropy(U_i);
      prec_i[1] = view.harten_entropy(U_i);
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

  std::cout << "Runtime parameters and cached inverses:\n\n";
  print_constants(constant_names, host_constants, device_constants);

  std::cout << "\nDerived quantities for " << n_states << " states:\n";
  print_quantities(quantities, host, device);
}
