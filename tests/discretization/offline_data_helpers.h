//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <string>

/*
 * Parameters for the rectangular domain [0,1]x[0,2], or [0,1]^2x[0,2]. The
 * strings extra and domain_extra are appended to the respective subsection
 * and can override earlier settings.
 */
template <int dim>
std::string domain(const std::string &ansatz,
                   const unsigned int refinement,
                   const std::string &extra = "",
                   const std::string &domain_extra = "")
{
  return "subsection Discretization\n"
         "  set finite element ansatz = " +
         ansatz + "\n" +
         "  set geometry = rectangular domain\n"
         "  set mesh refinement = " +
         std::to_string(refinement) + "\n" + extra +
         "  subsection rectangular domain\n" +
         (dim == 2 ? "    set position bottom left = 0, 0\n"
                     "    set position top right = 1, 2\n"
                     "    set subdivisions y = 2\n"
                   : "    set position bottom left = 0, 0, 0\n"
                     "    set position top right = 1, 1, 2\n"
                     "    set subdivisions x = 2\n"
                     "    set boundary condition back = no slip\n"
                     "    set boundary condition front = no slip\n") +
         "    set boundary condition left = slip\n"
         "    set boundary condition right = slip\n"
         "    set boundary condition bottom = dirichlet\n"
         "    set boundary condition top = dirichlet\n" +
         domain_extra +
         "  end\n"
         "end\n";
}

const std::string hanging = "  set mesh local refinement = 1\n"
                            "  set mesh local refinement region = x - 0.5\n";

const std::string periodic_y = "    set boundary condition bottom = periodic\n"
                               "    set boundary condition top = periodic\n";
