//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/euler_barotropic_all_mach/hyperbolic_system.h>
#include <ryujin/typed/initial_state.h>

#include <string>
#include <vector>

namespace ryujin
{
#ifndef DOXYGEN
  template <>
  auto InitialStateLibrary<EulerBarotropicAllMach::HyperbolicSystem,
                           1,
                           NUMBER>::defaults() -> std::vector<Creator>;
  template <>
  auto InitialStateLibrary<EulerBarotropicAllMach::HyperbolicSystem,
                           2,
                           NUMBER>::defaults() -> std::vector<Creator>;
  template <>
  auto InitialStateLibrary<EulerBarotropicAllMach::HyperbolicSystem,
                           3,
                           NUMBER>::defaults() -> std::vector<Creator>;

  extern template class Library<
      InitialState<EulerBarotropicAllMach::HyperbolicSystem, 1, NUMBER>,
      const EulerBarotropicAllMach::HyperbolicSystem &,
      const std::string &>;
  extern template class Library<
      InitialState<EulerBarotropicAllMach::HyperbolicSystem, 2, NUMBER>,
      const EulerBarotropicAllMach::HyperbolicSystem &,
      const std::string &>;
  extern template class Library<
      InitialState<EulerBarotropicAllMach::HyperbolicSystem, 3, NUMBER>,
      const EulerBarotropicAllMach::HyperbolicSystem &,
      const std::string &>;
#endif
} // namespace ryujin
