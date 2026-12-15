//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

/* Parameters of a small 2D isentropic vortex for the Euler equations. */
constexpr auto isentropic_vortex_parameters =
    "subsection B - Equation\n"
    "  set gamma = 1.4\n"
    "end\n"
    "subsection C - Discretization\n"
    "  set geometry        = rectangular domain\n"
    "  set mesh refinement = 3\n"
    "  subsection rectangular domain\n"
    "    set boundary condition bottom = dirichlet\n"
    "    set boundary condition left   = dirichlet\n"
    "    set boundary condition right  = dirichlet\n"
    "    set boundary condition top    = dirichlet\n"
    "    set position bottom left      = -5, -5\n"
    "    set position top right        =  5,  5\n"
    "  end\n"
    "end\n"
    "subsection E - InitialValues\n"
    "  set configuration = isentropic vortex\n"
    "  set direction     =  1,  1\n"
    "  set position      = -1, -1\n"
    "  subsection isentropic vortex\n"
    "    set advection velocity = 1\n"
    "    set beta               = 5\n"
    "  end\n"
    "end\n";
