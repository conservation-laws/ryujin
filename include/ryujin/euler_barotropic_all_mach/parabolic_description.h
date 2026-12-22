//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2025 - 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/euler_barotropic_all_mach/hyperbolic_description.h>
#include <ryujin/euler_barotropic_all_mach/parabolic_module.h>
#include <ryujin/euler_barotropic_all_mach/parabolic_system.h>

#include <concepts>

namespace ryujin
{
  namespace EulerBarotropicAllMach
  {
    /**
     * A struct that contains the parabolic system and the parabolic module
     * of an all-Mach IMEX splitting of the compressible Euler equations
     * with a barotropic equation of state: the hyperbolic system is
     * advanced with a restricted (cut-off) pressure and the remaining
     * acoustic part is treated implicitly in the parabolic module.
     *
     * The parabolic module can only be paired with
     * EulerBarotropicAllMach::HyperbolicDescription.
     *
     * @ingroup EulerBarotropicAllMachEquations
     */
    struct ParabolicDescription {
      using ParabolicSystem = EulerBarotropicAllMach::ParabolicSystem;

      template <typename HyperbolicDescription, int dim, typename Number>
        requires std::same_as<HyperbolicDescription,
                              EulerBarotropicAllMach::HyperbolicDescription>
      using ParabolicModule =
          EulerBarotropicAllMach::ParabolicModule<dim, Number>;
    };
  } // namespace EulerBarotropicAllMach
} // namespace ryujin
