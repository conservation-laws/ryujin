//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>

namespace ryujin
{
  namespace Concept
  {
    /**
     * @name Optional properties of the views of the Euler-type equations
     *
     * Equation independent code, such as the initial states of
     * EulerInitialStates, queries with these concepts which parts of the
     * equation of state a view provides.
     */
    //@{

    /**
     * The view provides the ratio of specific heats with gamma().
     *
     * @ingroup Concepts
     */
    template <typename V>
    concept HasGamma = requires(const V &view) { view.gamma(); };


    /**
     * The view provides the covolume constant \f$b\f$ and the reference
     * pressure \f$p_\infty\f$ of the interpolatory equation of state with
     * eos_covolume_constant() and eos_interpolation_pinfty().
     *
     * @ingroup Concepts
     */
    template <typename V>
    concept HasCovolume = requires(const V &view) {
      view.eos_covolume_constant();
      view.eos_interpolation_pinfty();
    };


    /**
     * The view provides a reference Mach number \f$\varepsilon\f$ with
     * mach_number().
     *
     * @ingroup Concepts
     */
    template <typename V>
    concept HasMachNumber = requires(const V &view) { view.mach_number(); };


    /**
     * The state contains the total energy as a component, which the view
     * returns with total_energy().
     *
     * @ingroup Concepts
     */
    template <typename V>
    concept HasEnergyEquation =
        requires(const V &view, const typename V::state_type &U) {
          view.total_energy(U);
        };


    /**
     * The view of a barotropic system that restricts its pressure law
     * provides the full (unrestricted) pressure law with full_pressure()
     * and full_speed_of_sound().
     *
     * @ingroup Concepts
     */
    template <typename V>
    concept HasFullPressure =
        requires(const V &view, const typename V::ScalarNumber rho) {
          view.full_pressure(rho);
          view.full_speed_of_sound(rho);
        };

    //@}
  } // namespace Concept
} // namespace ryujin
