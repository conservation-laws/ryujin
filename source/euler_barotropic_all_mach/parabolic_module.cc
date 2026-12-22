//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2025 - 2026 by the ryujin authors
//

#include <ryujin/euler_barotropic_all_mach/parabolic_description.h>
#include <ryujin/euler_barotropic_all_mach/parabolic_module.template.h>

namespace ryujin
{
  namespace EulerBarotropicAllMach
  {
    template class ParabolicModule<1, NUMBER>;
    template class ParabolicModule<2, NUMBER>;
    template class ParabolicModule<3, NUMBER>;
  } // namespace EulerBarotropicAllMach
} // namespace ryujin
