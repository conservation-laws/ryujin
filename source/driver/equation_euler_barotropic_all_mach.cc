//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2025 - 2026 by the ryujin authors
//

#include <ryujin/driver/equation.h>
#include <ryujin/euler_barotropic_all_mach/hyperbolic_description.h>
#include <ryujin/euler_barotropic_all_mach/parabolic_description.h>

namespace ryujin
{
  const EquationRegistration<EulerBarotropicAllMach::HyperbolicDescription,
                             EulerBarotropicAllMach::ParabolicDescription>
      registration("euler barotropic all mach");
} // namespace ryujin
