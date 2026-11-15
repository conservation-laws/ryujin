//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/euler_barotropic_all_mach/hyperbolic_description.h>
#include <ryujin/typed/hyperbolic_module.template.h>

namespace ryujin
{
  using HyperbolicDescription = EulerBarotropicAllMach::HyperbolicDescription;

  /* instantiations */

  template class HyperbolicModule<HyperbolicDescription, 1, NUMBER>;
  template class HyperbolicModule<HyperbolicDescription, 2, NUMBER>;
  template class HyperbolicModule<HyperbolicDescription, 3, NUMBER>;
} // namespace ryujin
