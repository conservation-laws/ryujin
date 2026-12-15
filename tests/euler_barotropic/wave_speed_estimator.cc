//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2025 - 2026 by the ryujin authors
//

// force distinct symbols in test
#define EulerBarotropic EulerBarotropicTest

#include <ryujin/euler_barotropic/hyperbolic_system.h>
#include <ryujin/linear_algebra/multicomponent_vector.h>
#define DEBUG_WAVE_SPEED_ESTIMATOR
#include <ryujin/base/simd.h>
#include <ryujin/euler_barotropic/wave_speed_estimator.h>

using namespace ryujin::EulerBarotropic;
using namespace ryujin;
using namespace dealii;

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  constexpr int dim = 1;

  HyperbolicSystem hyperbolic_system;
  WaveSpeedEstimator<double> wave_speed_estimator(hyperbolic_system);

  const auto wave_speed_estimator_view =
      wave_speed_estimator.view<dim, double>();

  /* state = [rho, u] */
  const auto riemann_data = [&](const std::array<double, 2> &state) {
    /* The view stores the selected equation of state, recreate it: */
    const auto view = hyperbolic_system.view<dim, double>();
    return std::array<double, 2>{state[1], view.beos_speed_of_sound(state[0])};
  };

  const auto test = [&](const std::array<double, 2> &U_i,
                        const std::array<double, 2> &U_j) {
    std::cout << std::endl;
    std::cout << U_i[0] << " " << U_i[1] << std::endl;
    std::cout << U_j[0] << " " << U_j[1] << std::endl;
    const auto rd_i = riemann_data(U_i);
    const auto rd_j = riemann_data(U_j);
    const auto lambda_max = wave_speed_estimator_view.compute(rd_i, rd_j);
    std::cout << lambda_max << std::endl;
  };

  const auto set_eos = [&](const std::string &eos) {
    std::stringstream parameters;
    parameters << "subsection HyperbolicSystem\n"
               << "set barotropic equation of state = " << eos << "\n"
               << "end\n"
               << std::endl;
    ParameterAcceptor::initialize(parameters);
  };

  std::cout << std::setprecision(16);
  std::cout << std::scientific;

  /* Primitive states [rho, u]: */
  for (const auto &eos : {"isentropic", "isothermal", "function"}) {
    set_eos(eos);

    /* Identical states at rest: */
    test({1., 0.}, {1., 0.});
    /* Density jump at rest: */
    test({1., 0.}, {0.125, 0.});
    /* Colliding states: */
    test({1., 2.}, {2., -3.});
    /* Receding states: */
    test({1., -2.}, {0.5, 1.});
    /* Supersonic states moving to the right: */
    test({0.5, 5.}, {2., 6.});
    /* Dilute left state, dense and fast right state: */
    test({1.e-3, 0.}, {10., -4.});
  }

  return 0;
}
