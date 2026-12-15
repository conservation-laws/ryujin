//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

// force distinct symbols in test
#define EulerAEOS EulerAEOSTest

#include <ryujin/base/simd.h>
#include <ryujin/euler_aeos/nasg_riemann_solver.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/vectorization.h>

#include <iomanip>
#include <iostream>

//
// Common test vectors of the tests nasg_riemann_solver-solve and
// nasg_riemann_solver-sample.
//

using namespace ryujin::EulerAEOS;
using namespace ryujin;
using namespace dealii;

using VA = VectorizedArray<double>;

constexpr NASGRiemannSolverOptions ideal_gas{.covolume = false,
                                             .pinf = false,
                                             .safe_division = true,
                                             .variable_gamma = false};

constexpr NASGRiemannSolverOptions nasg{};


/*
 * Riemann data [rho, u, p, gamma, a] of the state [rho, u, p, gamma]:
 */
template <typename Number = double>
std::array<Number, 5> riemann_data(const std::array<double, 4> &state,
                                   const double b,
                                   const double pinf)
{
  const auto &[rho, u, p, gamma] = state;
  const double a = std::sqrt(gamma * (p + pinf) / (rho * (1. - b * rho)));
  return {Number(rho), Number(u), Number(p), Number(gamma), Number(a)};
}


/*
 * The test for a single Riemann problem, to be defined by the test:
 */
template <typename Solver>
void test(const Solver &riemann_solver,
          const double b,
          const double pinf,
          const std::array<double, 4> &state_i,
          const std::array<double, 4> &state_j);


/*
 * Run test() on all test vectors.
 */
void run_tests(const std::string &ideal_gas_headline)
{
  constexpr double gamma = 7. / 5.;

  NASGRiemannSolver<double, ideal_gas> ideal_gas_solver("/IdealGas");
  ideal_gas_solver.set_gamma(gamma);

  NASGRiemannSolver<double, nasg> nasg_solver("/NASG");

  ParameterAcceptor::initialize();

  std::cout << std::setprecision(16);
  std::cout << std::scientific;

  std::cout << ideal_gas_headline << "\n" << std::endl;

  const auto ideal_gas_test = [&](const std::array<double, 3> &U_i,
                                  const std::array<double, 3> &U_j) {
    test(ideal_gas_solver,
         0.,
         0.,
         {U_i[0], U_i[1], U_i[2], gamma},
         {U_j[0], U_j[1], U_j[2], gamma});
  };

  /* Test 1: p* = 0.30313, u* = 0.92745, rho*L = 0.42632, rho*R = 0.26557 */
  ideal_gas_test({1., 0., 1.}, {0.125, 0., 0.1});
  /* Test 2: p* = 0.00189, u* = 0., rho*L = 0.02185, rho*R = 0.02185 */
  ideal_gas_test({1., -2., 0.4}, {1., 2., 0.4});
  /* Test 3: p* = 460.894, u* = 19.5975, rho*L = 0.57506, rho*R = 5.99924 */
  ideal_gas_test({1., 0., 1000.}, {1., 0., 0.01});
  /* Test 4: p* = 46.0950, u* = -6.19633, rho*L = 5.99242, rho*R = 0.57511 */
  ideal_gas_test({1., 0., 0.01}, {1., 0., 100.});
  /* Test 5: p* = 1691.64, u* = 8.68975, rho*L = 14.2823, rho*R = 31.0426 */
  ideal_gas_test({5.99924, 19.5975, 460.894}, {5.99242, -6.19633, 46.0950});
  /* Vacuum generation: */
  ideal_gas_test({1., -4., 0.4}, {1., 4., 0.4});
  /* Leblanc: */
  ideal_gas_test({1., 0., 2. / 30.}, {1.e-3, 0., 2. / 3. * 1.e-10});

  std::cout << "NASG, variable gamma:\n" << std::endl;

  for (const auto &[b, pinf] : {std::pair{0., 0.},
                                std::pair{0.1, 0.},
                                std::pair{0., 2.},
                                std::pair{0.1, 2.}}) {
    std::cout << "b = " << b << ", pinf = " << pinf << "\n" << std::endl;
    nasg_solver.set_equation_of_state(b, pinf, false);

    /* rarefaction - shock */
    test(nasg_solver, b, pinf, {1., 0., 1., 1.4}, {0.125, 0., 0.1, 5. / 3.});
    /* shock - shock */
    test(nasg_solver, b, pinf, {1., 2., 1., 1.4}, {2., -2., 1., 3.});
    /* rarefaction - rarefaction */
    test(nasg_solver, b, pinf, {1., -1., 1., 1.4}, {1.5, 1., 2., 2.});
    /* vacuum generation */
    test(nasg_solver, b, pinf, {1., -20., 1., 1.4}, {1., 20., 1., 1.4});
  }
}
