//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/euler_barotropic_all_mach/hyperbolic_description.h>
#include <ryujin/typed/solution_transfer.template.h>

namespace ryujin
{
  using HyperbolicDescription = EulerBarotropicAllMach::HyperbolicDescription;

  template class SolutionTransfer<HyperbolicDescription, 1, 1, NUMBER>;
  template class SolutionTransfer<HyperbolicDescription, 2, 2, NUMBER>;
  template class SolutionTransfer<HyperbolicDescription, 3, 3, NUMBER>;
} // namespace ryujin
