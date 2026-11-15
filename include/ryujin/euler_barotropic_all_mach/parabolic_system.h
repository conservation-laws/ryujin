//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2025 - 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/interface/parabolic_system.h>

namespace ryujin
{
  namespace EulerBarotropicAllMach
  {
    /**
     * The implicit acoustic subsystem of the all-Mach IMEX splitting of
     * the barotropic Euler equations: a pressure projection enforcing the
     * low Mach divergence constraint. The potential \f$\phi\f$ is stored
     * as dynamic state vector.
     *
     * @ingroup EulerBarotropicAllMachEquations
     */
    class ParabolicSystem final : public Interface::ParabolicSystem
    {
    public:
      /**
       * Constructor.
       */
      ParabolicSystem(const std::string &subsection = "/ParabolicSystem");
    }; /* ParabolicSystem */


    inline ParabolicSystem::ParabolicSystem(const std::string &subsection)
        : Interface::ParabolicSystem("All-Mach implicit acoustic correction",
                                     {{{"phi"}, {"phi"}, {"phi"}}},
                                     {},
                                     subsection)
    {
    }
  } // namespace EulerBarotropicAllMach
} // namespace ryujin
