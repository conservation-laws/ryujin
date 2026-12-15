//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/shallow_water/indicator.h>

#include "../device_test.h"

//
// Test that the IndicatorView can be used on the device memory space: We
// run the stencil-based indicator (reset(), accumulate(), alpha()) over a
// set of states on the host and on the default memory space and print both
// results.
//
// We set nondefault runtime parameters. The first state is a dry state.
//

using namespace ryujin;

constexpr int dim = 2;
constexpr unsigned int problem_dimension = 1 + dim;
constexpr unsigned int n_states = 8;

constexpr Quantity quantities[]{{"evc_factor", 1}, {"alpha", 1}};
constexpr unsigned int n_results = n_entries(quantities);


template <typename MemorySpace>
auto compute_quantities(const ShallowWater::HyperbolicSystem &hyperbolic_system,
                        const ShallowWater::Indicator<double> &indicator,
                        MultiComponentVector<double> &U,
                        MultiComponentVector<double> &precomputed,
                        MultiComponentVector<double> &initial_precomputed)
{
  using SystemView =
      ShallowWater::HyperbolicSystemView<dim, double, MemorySpace>;

  const auto system_view = hyperbolic_system.view<dim, double, MemorySpace>();
  const auto indicator_view = indicator.view<dim, double, MemorySpace>();

  U.move_to_memory_space<MemorySpace>();
  precomputed.move_to_memory_space<MemorySpace>();
  initial_precomputed.move_to_memory_space<MemorySpace>();

  const auto U_view = U.view<problem_dimension, MemorySpace>();
  const typename SystemView::PrecomputedVectorView pv =
      precomputed.view<SystemView::n_precomputed_values, MemorySpace>();
  const typename SystemView::InitialPrecomputedVectorView ipv =
      initial_precomputed
          .view<SystemView::n_initial_precomputed_values, MemorySpace>();

  /* Two c_ij vectors and a scaled measure used for the stencil: */

  dealii::Tensor<1, dim, double> c_ij_1;
  c_ij_1[0] = 0.25;
  c_ij_1[1] = 0.5;

  dealii::Tensor<1, dim, double> c_ij_2;
  c_ij_2[0] = -0.5;
  c_ij_2[1] = 0.125;

  const double hd_i = 0.01;

  return evaluate<MemorySpace>(n_states, [=](const unsigned int i) {
    const unsigned int j_1 = (i + 1) % n_states;
    const unsigned int j_2 = (i + 7) % n_states;
    const auto U_i = U_view.read_tensor(i);
    const auto U_j_1 = U_view.read_tensor(j_1);
    const auto U_j_2 = U_view.read_tensor(j_2);

    const auto flux_i = system_view.flux_contribution(pv, ipv, i, U_i);
    const auto flux_j_1 = system_view.flux_contribution(pv, ipv, &j_1, U_j_1);
    const auto flux_j_2 = system_view.flux_contribution(pv, ipv, &j_2, U_j_2);

    /* The view is stateful, work on a copy: */
    auto view = indicator_view;
    view.reset(pv, i, U_i, flux_i);
    view.accumulate(pv, &j_1, U_j_1, flux_j_1, c_ij_1);
    view.accumulate(pv, &j_2, U_j_2, flux_j_2, c_ij_2);

    dealii::Tensor<1, n_results, double> result;
    result[0] = view.evc_factor();
    result[1] = view.alpha(hd_i);
    return result;
  });
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::setprecision(10);
  std::cout << std::scientific;

  ShallowWater::HyperbolicSystem hyperbolic_system;
  ShallowWater::Indicator<double> indicator(hyperbolic_system);

  /* Exercise the parse_parameters_call_back() update path: */

  std::stringstream parameters;
  parameters << "subsection HyperbolicSystem\n"
             << "set gravity = 10.0\n"
             << "set reference water depth = 2.0\n"
             << "end\n"
             << "subsection Indicator\n"
             << "set evc factor = 0.75\n"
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

  const auto host = compute_quantities<HostSpace>(
      hyperbolic_system, indicator, U, precomputed, initial_precomputed);
  const auto device = compute_quantities<DefaultSpace>(
      hyperbolic_system, indicator, U, precomputed, initial_precomputed);

  std::cout << "Indicator quantities for " << n_states << " states:\n";
  print_quantities(quantities, host, device);
}
