//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "nasg_riemann_solver_helpers.h"

/*
 * Test NASGRiemannSolverView::sample():
 *
 *  - the ideal gas tests 1 - 5 of Toro, Table 4.1, a case with vacuum
 *    generation, and Leblanc,
 *  - variable gamma, covolume and pinf.
 *
 * We print the solution in every region and verify continuity at the
 * head and tail of rarefaction fans, and the characteristic relation, the
 * isentrope, and the Riemann invariant inside of rarefaction fans.
 * Additionally, we verify that a vectorized sample() with different xi
 * per lane agrees with the scalar variant.
 */

template <typename Solver>
void test(const Solver &riemann_solver,
          const double b,
          const double pinf,
          const std::array<double, 4> &state_i,
          const std::array<double, 4> &state_j)
{
  const auto rd_i = riemann_data(state_i, b, pinf);
  const auto rd_j = riemann_data(state_j, b, pinf);

  const auto solver = riemann_solver.template view<double>();
  const auto vsolver = riemann_solver.template view<VA>();

  const auto solution = solver.solve(rd_i, rd_j);
  const auto vsolution = vsolver.solve(riemann_data<VA>(state_i, b, pinf),
                                       riemann_data<VA>(state_j, b, pinf));

  const double l1m = solution.lambda1_minus;
  const double l1p = solution.lambda1_plus;
  const double u_star = solution.u_star;
  const double l3m = solution.lambda3_minus;
  const double l3p = solution.lambda3_plus;

  std::cout << "left:  " << state_i[0] << " " << state_i[1] << " " << state_i[2]
            << " " << state_i[3] << "\n";
  std::cout << "right: " << state_j[0] << " " << state_j[1] << " " << state_j[2]
            << " " << state_j[3] << "\n";

  /*
   * Print the solution at one point in every region:
   */

  const double width = std::max(1., l3p - l1m);
  const std::vector<std::pair<std::string, double>> regions{
      {"left        ", l1m - 0.5 * width},
      {"left fan    ", 0.5 * (l1m + l1p)},
      {"left star   ", 0.5 * (l1p + u_star)},
      {"right star  ", 0.5 * (u_star + l3m)},
      {"right fan   ", 0.5 * (l3m + l3p)},
      {"right       ", l3p + 0.5 * width},
  };

  std::cout << std::setprecision(6);
  for (const auto &[name, xi] : regions) {
    /* Do not sample exactly at a shock: */
    if (xi == l1m || xi == l3p) {
      std::cout << name << "(shock)\n";
      continue;
    }
    const auto [rho, u, p, gamma, a] = solver.sample(solution, xi);
    std::cout << name << "xi = " << std::setw(14) << xi
              << "  [rho, u, p] = " << std::setw(14) << rho << std::setw(14)
              << u << std::setw(14) << p << "\n";
  }
  std::cout << std::setprecision(16);

  const auto check =
      [&](const std::string &name, const double residual, const double scale) {
        if (!(std::abs(residual) <= 1.e-10 * scale))
          std::cout << "FAILED: " << name << " residual = " << residual << "\n";
      };

  const bool vacuum = solution.p_star + pinf <= 0.;

  /*
   * Rarefaction fans:
   */

  std::vector<double> sample_points;
  for (const auto &[name, xi] : regions)
    if (xi != l1m && xi != l3p)
      sample_points.push_back(xi);

  for (const auto &[state, rd, head, tail, sign] :
       {std::tuple{state_i, rd_i, l1m, l1p, -1.},
        std::tuple{state_j, rd_j, l3p, l3m, 1.}}) {
    const auto &[rho_Z, u_Z, p_Z, gamma] = state;
    if (solution.p_star >= p_Z)
      continue;

    /* Continuity at head and tail of the fan: */
    for (const double xi : {head, tail}) {
      const double delta = 1.e-10 * std::max(1., std::abs(xi));
      const auto U = solver.sample(solution, xi - delta);
      const auto V = solver.sample(solution, xi + delta);
      sample_points.push_back(xi - delta);
      sample_points.push_back(xi + delta);

      double value = 0.;
      for (unsigned int k = 0; k < 3; ++k) {
        /* The velocity is discontinuous at a vacuum front: */
        if (vacuum && xi == tail && k == 1)
          continue;
        value = std::max(value,
                         std::abs(U[k] - V[k]) / std::max(1., std::abs(V[k])));
      }
      if (!(value <= 1.e-7))
        std::cout << "FAILED: continuity at xi = " << xi
                  << " difference = " << value << "\n";
    }

    /* Characteristic, isentrope, and Riemann invariant inside the fan: */
    const double entropy_Z = (p_Z + pinf) * std::pow(1. / rho_Z - b, gamma);
    const double invariant_Z =
        u_Z - sign * 2. * rd[4] * (1. - b * rho_Z) / (gamma - 1.);

    for (const double theta : {0.25, 0.5, 0.75}) {
      const double xi = head + theta * (tail - head);
      const auto [rho, u, p, gamma_xi, a] = solver.sample(solution, xi);

      check("characteristic", xi - (u + sign * a), std::max(1., std::abs(xi)));
      check("isentrope",
            (p + pinf) * std::pow(1. / rho - b, gamma) - entropy_Z,
            entropy_Z);
      check("Riemann invariant",
            u - sign * 2. * a * (1. - b * rho) / (gamma - 1.) - invariant_Z,
            std::max(1., std::abs(invariant_Z)));
    }
  }

  /*
   * Vectorized sample() with a different xi in every lane:
   */

  bool simd_matches = true;
  for (unsigned int n = 0; n < sample_points.size(); n += VA::size()) {
    VA xi;
    for (unsigned int l = 0; l < VA::size(); ++l)
      xi[l] = sample_points[(n + l) % sample_points.size()];

    const auto V = vsolver.sample(vsolution, xi);
    for (unsigned int l = 0; l < VA::size(); ++l) {
      const auto U = solver.sample(solution, xi[l]);
      for (unsigned int k = 0; k < 5; ++k)
        simd_matches &=
            std::abs(V[k][l] - U[k]) <= 1.e-12 * std::max(1., std::abs(U[k]));
    }
  }

  std::cout << (simd_matches ? "" : "SIMD MISMATCH\n") << std::endl;
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  run_tests("Ideal gas (Toro, Table 4.1):");

  return 0;
}
