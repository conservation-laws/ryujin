//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "nasg_riemann_solver_helpers.h"

/*
 * Test NASGRiemannSolverView::solve():
 *
 *  - the ideal gas tests 1 - 5 of Toro, Table 4.1 (exact values in
 *    Table 4.3), and a case with vacuum generation,
 *  - variable gamma, covolume and pinf, where we verify phi(p_star) = 0,
 *    mass conservation across shocks, and the isentrope across
 *    rarefaction waves.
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

  const auto pack = [](const auto &s) {
    return std::array{s.p_star,
                      s.u_star,
                      s.rho_star_left,
                      s.rho_star_right,
                      s.lambda1_minus,
                      s.lambda1_plus,
                      s.lambda3_minus,
                      s.lambda3_plus};
  };
  const auto values = pack(solution);
  const auto vvalues = pack(vsolution);

  bool simd_matches = true;
  for (unsigned int k = 0; k < values.size(); ++k)
    for (unsigned int l = 0; l < VA::size(); ++l)
      simd_matches &= std::abs(vvalues[k][l] - values[k]) <=
                      1.e-14 * std::max(1., std::abs(values[k]));

  const auto &[p_star,
               u_star,
               rho_star_left,
               rho_star_right,
               lambda1_minus,
               lambda1_plus,
               lambda3_minus,
               lambda3_plus] = values;

  std::cout << "left:  " << state_i[0] << " " << state_i[1] << " " << state_i[2]
            << " " << state_i[3] << "\n";
  std::cout << "right: " << state_j[0] << " " << state_j[1] << " " << state_j[2]
            << " " << state_j[3] << "\n";

  std::cout << std::setprecision(5);
  std::cout << "p_star         = " << p_star << "\n"
            << "u_star         = " << u_star << "\n"
            << "rho_star_left  = " << rho_star_left << "\n"
            << "rho_star_right = " << rho_star_right << "\n"
            << "lambda1_minus  = " << lambda1_minus << "\n"
            << "lambda1_plus   = " << lambda1_plus << "\n"
            << "lambda3_minus  = " << lambda3_minus << "\n"
            << "lambda3_plus   = " << lambda3_plus << "\n";
  std::cout << std::setprecision(16);

  const bool ordered = lambda1_minus <= lambda1_plus &&
                       lambda1_plus <= u_star && u_star <= lambda3_minus &&
                       lambda3_minus <= lambda3_plus;

  /*
   * Consistency checks. Relative residuals are compared against a
   * tolerance:
   */

  const auto check =
      [&](const std::string &name, const double residual, const double scale) {
        if (std::abs(residual) > 1.e-10 * scale)
          std::cout << "FAILED: " << name << " residual = " << residual << "\n";
      };

  const bool vacuum = p_star + pinf <= 0.;

  if (!vacuum) {
    const double phi = solver.phi(rd_i, rd_j, p_star);
    check("phi(p_star)",
          phi,
          std::max({1., std::abs(state_i[1]), std::abs(state_j[1]), rd_i[4]}));
  }

  for (const auto &[state, rho_star, lambda] :
       {std::tuple{state_i, rho_star_left, lambda1_minus},
        std::tuple{state_j, rho_star_right, lambda3_plus}}) {
    const auto &[rho, u, p, gamma] = state;
    if (vacuum) {
      check("rho_star (vacuum)", rho_star, 1.);
    } else if (p_star >= p) {
      /* Mass conservation across the shock: */
      check("Rankine-Hugoniot",
            rho * (u - lambda) - rho_star * (u_star - lambda),
            rho * std::abs(u - lambda));
    } else {
      /* Isentrope (p + pinf) (1 / rho - b)^gamma = const: */
      const double left = (p + pinf) * std::pow(1. / rho - b, gamma);
      const double right = (p_star + pinf) * std::pow(1. / rho_star - b, gamma);
      check("isentrope", left - right, left);
    }
  }

  std::cout << (ordered ? "" : "WAVE SPEEDS NOT ORDERED\n")
            << (simd_matches ? "" : "SIMD MISMATCH\n") << std::endl;
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  run_tests("Ideal gas (Toro, Table 4.1 and 4.3):");

  return 0;
}
