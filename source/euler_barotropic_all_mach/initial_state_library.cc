//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <euler/initial_state_defaults.h>
#include <ryujin/euler_barotropic_all_mach/initial_state_library.h>

namespace ryujin
{
  using HyperbolicSystem = EulerBarotropicAllMach::HyperbolicSystem;

  template <>
  auto InitialStateLibrary<HyperbolicSystem, 1, NUMBER>::defaults()
      -> std::vector<Creator>
  {
    return EulerInitialStates::defaults<HyperbolicSystem, 1, NUMBER>();
  }

  template <>
  auto InitialStateLibrary<HyperbolicSystem, 2, NUMBER>::defaults()
      -> std::vector<Creator>
  {
    return EulerInitialStates::defaults<HyperbolicSystem, 2, NUMBER>();
  }

  template <>
  auto InitialStateLibrary<HyperbolicSystem, 3, NUMBER>::defaults()
      -> std::vector<Creator>
  {
    return EulerInitialStates::defaults<HyperbolicSystem, 3, NUMBER>();
  }

  /* instantiations */

  template class Library<InitialState<HyperbolicSystem, 1, NUMBER>,
                         const HyperbolicSystem &,
                         const std::string &>;
  template class Library<InitialState<HyperbolicSystem, 2, NUMBER>,
                         const HyperbolicSystem &,
                         const std::string &>;
  template class Library<InitialState<HyperbolicSystem, 3, NUMBER>,
                         const HyperbolicSystem &,
                         const std::string &>;
} // namespace ryujin
