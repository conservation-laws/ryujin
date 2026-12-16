//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/shallow_water/hyperbolic_system.h>

#include "../device_test.h"

//
// Test that the HyperbolicSystemView can be used on the device memory
// space: We compute all runtime parameters and derived quantities of the
// view on the host and on the default memory space and print both results.
//
// We set nondefault runtime parameters so that the
// parse_parameters_call_back() update path is exercised. The first state
// is a dry state.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 1 + dim;
constexpr unsigned int n_states = 8;

constexpr const char *constant_names[]{"gravity",
                                       "manning_friction_coefficient",
                                       "reference_water_depth",
                                       "dry_state_relaxation_small",
                                       "dry_state_relaxation_large"};
constexpr unsigned int n_constants = std::size(constant_names);

constexpr Quantity quantities[]{
    {"water_depth", 1},
    {"inverse_water_depth_mollified", 1},
    {"water_depth_sharp", 1},
    {"inverse_water_depth_sharp", 1},
    {"filter_dry_water_depth", 1},
    {"momentum", dim},
    {"kinetic_energy", 1},
    {"pressure", 1},
    {"speed_of_sound", 1},
    {"mathematical_entropy", 1},
    {"mathematical_entropy_derivative", problem_dimension},
    {"is_admissible", 1},
    {"f", problem_dimension * dim},
    {"g", problem_dimension * dim},
    {"star_state", problem_dimension},
    {"equilibrated_states", 2 * problem_dimension},
    {"flux_divergence", problem_dimension},
    {"high_order_flux_divergence", problem_dimension},
    {"affine_shift", problem_dimension},
    {"manning_friction", problem_dimension},
    {"nodal_source (i)", problem_dimension},
    {"nodal_source (js)", problem_dimension},
    {"to_primitive_state", problem_dimension},
    {"from_primitive_state", problem_dimension},
    {"from_initial_state", problem_dimension},
    {"apply_galilei_transform", problem_dimension},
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
 * Runtime parameters. These do not depend on a state and are thus computed
 * separately:
 */
template <typename MemorySpace>
auto compute_constants(const ShallowWater::HyperbolicSystem &hyperbolic_system)
{
  const auto view = hyperbolic_system.view<dim, double, MemorySpace>();

  return evaluate<MemorySpace>(1, [=](const unsigned int) {
    dealii::Tensor<1, n_constants, double> result;
    unsigned int k = 0;

    append(result, k, view.gravity());
    append(result, k, view.manning_friction_coefficient());
    append(result, k, view.reference_water_depth());
    append(result, k, view.dry_state_relaxation_small());
    append(result, k, view.dry_state_relaxation_large());

    Assert(k == n_constants, dealii::ExcInternalError());
    return result;
  })[0];
}


template <typename MemorySpace>
auto compute_quantities(const ShallowWater::HyperbolicSystem &hyperbolic_system,
                        MultiComponentVector<double> &U,
                        MultiComponentVector<double> &precomputed,
                        MultiComponentVector<double> &initial_precomputed)
{
  using View = ShallowWater::HyperbolicSystemView<dim, double, MemorySpace>;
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
   * A second state, a normal, a c_ij, a d_ij, and a time-step size used
   * for the computations below:
   */

  state_type primitive_bar;
  primitive_bar[0] = 1.4;
  primitive_bar[1] = 0.3;
  primitive_bar[2] = -0.2;
  const auto U_bar = view.from_primitive_state(primitive_bar);

  dealii::Tensor<1, dim, double> normal;
  normal[0] = 0.6;
  normal[1] = -0.8;

  dealii::Tensor<1, dim, double> c_ij;
  c_ij[0] = 0.25;
  c_ij[1] = 0.5;

  const double d_ij = 0.75;
  const double tau = 0.1;

  return evaluate<MemorySpace>(n_states, [=](const unsigned int i) {
    const unsigned int j = (i + 1) % n_states;
    const auto U = U_view.read_tensor(i);

    dealii::Tensor<1, n_results, double> result;
    unsigned int k = 0;

    append(result, k, view.water_depth(U));
    append(result, k, view.inverse_water_depth_mollified(U));
    append(result, k, view.water_depth_sharp(U));
    append(result, k, view.inverse_water_depth_sharp(U));
    append(result, k, view.filter_dry_water_depth(view.water_depth(U)));
    append(result, k, view.momentum(U));
    append(result, k, view.kinetic_energy(U));
    append(result, k, view.pressure(U));
    append(result, k, view.speed_of_sound(U));
    append(result, k, view.mathematical_entropy(U));
    append(result, k, view.mathematical_entropy_derivative(U));
    append(result, k, view.is_admissible(U) ? 1. : 0.);
    append(result, k, view.f(U));
    append(result, k, view.g(U));

    /*
     * Exercise both flux_contribution() variants. The flux contribution
     * consists of the state, the bathymetry, and the regularized velocity:
     */
    const auto flux_i = view.flux_contribution(pv, ipv, i, U);
    const auto flux_j = view.flux_contribution(pv, ipv, &j, U_bar);

    {
      const auto &[U_i, Z_i, V_i] = flux_i;
      const auto &[U_j, Z_j, V_j] = flux_j;
      append(result, k, view.star_state(U_i, V_i, Z_i, Z_j));
    }

    append(result, k, view.equilibrated_states(flux_i, flux_j));
    append(result, k, view.flux_divergence(flux_i, flux_j, c_ij));
    append(result, k, view.high_order_flux_divergence(flux_i, flux_j, c_ij));
    append(result, k, view.affine_shift(flux_i, flux_j, c_ij, d_ij));

    {
      const auto &[eta_m, h_star, factor] =
          pv.template read_tensor<double, precomputed_type>(i);
      append(result, k, view.manning_friction(U, h_star, factor, tau));
    }

    /* Exercise both nodal_source() variants: */
    append(result, k, view.nodal_source(pv, ipv, i, U, tau));
    append(result, k, view.nodal_source(pv, ipv, &j, U_bar, tau));

    const auto primitive_state = view.to_primitive_state(U);
    append(result, k, primitive_state);
    append(result, k, view.from_primitive_state(primitive_state));

    {
      /* Exercise expand_state() with a one dimensional initial state: */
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

  ShallowWater::HyperbolicSystem hyperbolic_system;

  /* Exercise the parse_parameters_call_back() update path: */

  std::stringstream parameters;
  parameters << "subsection HyperbolicSystem\n"
             << "set gravity = 10.0\n"
             << "set manning friction coefficient = 0.05\n"
             << "set reference water depth = 2.0\n"
             << "set dry state relaxation small = 50\n"
             << "set dry state relaxation large = 5000\n"
             << "end" << std::endl;
  dealii::ParameterAcceptor::initialize(parameters);

  using View = ShallowWater::HyperbolicSystemView<dim, double, HostSpace>;
  const auto view = hyperbolic_system.view<dim, double, HostSpace>();

  auto U = create_vector(n_states, problem_dimension);
  auto precomputed = create_vector(n_states, View::n_precomputed_values);
  /* The precomputed initial values store the bathymetry: */
  auto initial_precomputed =
      create_vector(n_states, View::n_initial_precomputed_values);

  /*
   * Fill states, precomputed values, and the bathymetry on the host
   * space. The first state is a dry state. The bathymetry is chosen such
   * that it increases from every wet state i to its neighbor (i + 1) %
   * n_states:
   */

  {
    const auto U_view = U.view<problem_dimension>();
    const auto precomputed_view =
        precomputed.view<View::n_precomputed_values>();
    const auto initial_precomputed_view =
        initial_precomputed.view<View::n_initial_precomputed_values>();

    for (unsigned int i = 0; i < n_states; ++i) {
      typename View::state_type primitive;
      primitive[0] = 0.25 * i;
      primitive[1] = 0.8 * i;
      primitive[2] = -0.4 * i;
      const auto U_i = view.from_primitive_state(primitive);
      U_view.write_tensor(U_i, i);

      const typename View::precomputed_type prec_i{
          view.mathematical_entropy(U_i),
          ryujin::pow(view.water_depth_sharp(U_i), 4. / 3.),
          view.manning_friction_factor(U_i)};
      precomputed_view.write_tensor(prec_i, i);

      const typename View::initial_precomputed_type bathymetry_i{
          0.05 * ((i + 7) % n_states)};
      initial_precomputed_view.write_tensor(bathymetry_i, i);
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
