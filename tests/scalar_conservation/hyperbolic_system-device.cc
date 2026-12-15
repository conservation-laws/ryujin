//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/scalar_conservation/hyperbolic_system.h>

#include "../device_test.h"

//
// Test that the HyperbolicSystemView can be used on the device memory
// space: We compute all runtime parameters and derived quantities of the
// view on the host and on the default memory space and print both results.
//
// We select a nondefault flux with a nondefault derivative approximation
// delta so that the parse_parameters_call_back() update path is exercised.
// The flux and its gradient are evaluated on the host and stored as
// precomputed values.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 1;
constexpr unsigned int n_states = 8;

constexpr const char *constant_names[]{"derivative_approximation_delta"};
constexpr unsigned int n_constants = std::size(constant_names);

constexpr Quantity quantities[]{
    {"state", 1},
    {"square_entropy", 1},
    {"square_entropy_derivative", 1},
    {"kruzkov_entropy", 1},
    {"kruzkov_entropy_derivative", 1},
    {"is_admissible", 1},
    {"construct_flux_tensor", dim},
    {"construct_flux_gradient_tensor", dim},
    {"flux_contribution (i)", problem_dimension * dim},
    {"flux_contribution (js)", problem_dimension * dim},
    {"flux_divergence", problem_dimension},
    {"expand_state", problem_dimension},
    {"to_primitive_state", problem_dimension},
    {"from_primitive_state", problem_dimension},
    {"apply_galilei_transform", problem_dimension},
    {"apply_boundary_conditions<dirichlet>", problem_dimension},
};
constexpr unsigned int n_results = n_entries(quantities);


/*
 * Runtime parameters. These do not depend on a state and are thus computed
 * separately:
 */
template <typename MemorySpace>
auto compute_constants(
    const ScalarConservation::HyperbolicSystem &hyperbolic_system)
{
  const auto view = hyperbolic_system.view<dim, double, MemorySpace>();

  return evaluate<MemorySpace>(1, [=](const unsigned int) {
    dealii::Tensor<1, n_constants, double> result;
    result[0] = view.derivative_approximation_delta();
    return result;
  })[0];
}


template <typename MemorySpace>
auto compute_quantities(
    const ScalarConservation::HyperbolicSystem &hyperbolic_system,
    MultiComponentVector<double> &U,
    MultiComponentVector<double> &precomputed,
    MultiComponentVector<double> &initial_precomputed)
{
  using View =
      ScalarConservation::HyperbolicSystemView<dim, double, MemorySpace>;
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

  /* A second state, a normal, and a c_ij used for the computations below: */

  state_type U_bar;
  U_bar[0] = 0.7;

  dealii::Tensor<1, dim, double> normal;
  normal[0] = 0.6;
  normal[1] = -0.8;

  dealii::Tensor<1, dim, double> c_ij;
  c_ij[0] = 0.25;
  c_ij[1] = 0.5;

  return evaluate<MemorySpace>(n_states, [=](const unsigned int i) {
    const unsigned int j = (i + 1) % n_states;
    const auto U = U_view.read_tensor(i);

    dealii::Tensor<1, n_results, double> result;
    unsigned int k = 0;

    const auto u = view.state(U);
    const auto u_bar = view.state(U_bar);

    append(result, k, u);
    append(result, k, view.square_entropy(u));
    append(result, k, view.square_entropy_derivative(u));
    append(result, k, view.kruzkov_entropy(u_bar, u));
    append(result, k, view.kruzkov_entropy_derivative(u_bar, u));
    append(result, k, view.is_admissible(U) ? 1. : 0.);

    const auto prec_i = pv.template read_tensor<double, precomputed_type>(i);
    append(result, k, view.construct_flux_tensor(prec_i));
    append(result, k, view.construct_flux_gradient_tensor(prec_i));

    /* Exercise both flux_contribution() variants: */
    const auto flux_i = view.flux_contribution(pv, ipv, i, U);
    const auto flux_j = view.flux_contribution(pv, ipv, &j, U_bar);
    append(result, k, flux_i);
    append(result, k, flux_j);
    append(result, k, view.flux_divergence(flux_i, flux_j, c_ij));

    append(result, k, view.expand_state(U));

    const auto primitive_state = view.to_primitive_state(U);
    append(result, k, primitive_state);
    append(result, k, view.from_primitive_state(primitive_state));

    const auto identity = [](const auto &momentum) { return momentum; };
    append(result, k, view.apply_galilei_transform(U, identity));

    /*
     * Only Dirichlet boundary conditions are implemented in
     * apply_boundary_conditions().
     */
    const auto dirichlet_data = [=]() { return U_bar; };
    append(result,
           k,
           view.apply_boundary_conditions(
               Boundary::dirichlet, U, normal, dirichlet_data));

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

  /* Exercise the parse_parameters_call_back() update path: */

  std::stringstream parameters;
  parameters << "subsection HyperbolicSystem\n"
             << "set flux = function\n"
             << "subsection function\n"
             << "set expression = 0.5*u*u;u*u*u/3\n"
             << "set derivative approximation delta = 1.0e-4\n"
             << "end\n"
             << "end" << std::endl;
  dealii::ParameterAcceptor::initialize(parameters);

  using View = ScalarConservation::HyperbolicSystemView<dim, double, HostSpace>;
  const auto view = hyperbolic_system.view<dim, double, HostSpace>();

  auto U = create_vector(n_states, problem_dimension);
  auto precomputed = create_vector(n_states, View::n_precomputed_values);
  /* Note: we do not have any precomputed initial values. */
  auto initial_precomputed =
      create_vector(n_states, View::n_initial_precomputed_values);

  /*
   * Fill states and precomputed values on the host space. The flux and
   * its gradient are computed by calling into the selected flux, which is
   * only possible on the host:
   */

  {
    const auto U_view = U.view<problem_dimension>();
    const auto precomputed_view =
        precomputed.view<View::n_precomputed_values>();

    for (unsigned int i = 0; i < n_states; ++i) {
      typename View::state_type U_i;
      U_i[0] = -1.5 + 0.5 * i;
      U_view.write_tensor(U_i, i);

      const auto u_i = view.state(U_i);
      const auto f_i = view.flux_function(u_i);
      const auto df_i = view.flux_gradient_function(u_i);

      typename View::precomputed_type prec_i;
      for (unsigned int d = 0; d < dim; ++d) {
        prec_i[d] = f_i[d];
        prec_i[dim + d] = df_i[d];
      }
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

  std::cout << "Runtime parameters:\n\n";
  print_constants(constant_names, host_constants, device_constants);

  std::cout << "\nDerived quantities for " << n_states << " states:\n";
  print_quantities(quantities, host, device);
}
