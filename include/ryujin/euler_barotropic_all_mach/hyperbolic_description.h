//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/euler_barotropic/indicator.h>
#include <ryujin/euler_barotropic/limiter.h>
#include <ryujin/euler_barotropic/wave_speed_estimator.h>
#include <ryujin/euler_barotropic_all_mach/hyperbolic_system.h>
#include <ryujin/typed/hyperbolic_module.h>

namespace ryujin
{
  namespace EulerBarotropicAllMach
  {
    /**
     * The hyperbolic description of the all-Mach IMEX scheme for the
     * barotropic Euler equations: the hyperbolic system
     * EulerBarotropicAllMach::HyperbolicSystem with the indicator and wave
     * speed estimator, and the limiter of the barotropic Euler equations.
     *
     * @ingroup EulerBarotropicAllMachEquations
     */
    struct HyperbolicDescription {
      using HyperbolicSystem = EulerBarotropicAllMach::HyperbolicSystem;

      template <int dim, typename Number>
      using InitialValues =
          ryujin::InitialValues<HyperbolicSystem, dim, Number>;

      template <typename ScalarNumber = double>
      using Indicator = EulerBarotropic::Indicator<ScalarNumber>;

      template <typename ScalarNumber = double>
      using Limiter = EulerBarotropic::Limiter<ScalarNumber>;

      template <typename ScalarNumber = double>
      using WaveSpeedEstimator =
          EulerBarotropic::WaveSpeedEstimator<ScalarNumber>;

      template <int dim, typename Number>
      using HyperbolicModule =
          ryujin::HyperbolicModule<HyperbolicDescription, dim, Number>;
    };
  } // namespace EulerBarotropicAllMach
} // namespace ryujin
