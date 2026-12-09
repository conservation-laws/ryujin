//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/concept/euler_view.h>
#include <ryujin/typed/initial_state.h>

namespace ryujin
{
  namespace EulerInitialStates
  {
    /**
     * The shock-entropy wave interaction problem of Example 8 in
     * @cite Shu1989: a Mach 3 shock at x = -4 runs into the density
     * perturbation rho = 1 + 0.2 sin(5 x), u = 0, p = 1.
     *
     * @note The @p t argument is ignored.
     *
     * @ingroup EulerEquations
     */
    template <typename HyperbolicSystem, int dim, typename Number>
    class ShuOsher : public InitialState<HyperbolicSystem, dim, Number>
    {
    public:
      using View = typename HyperbolicSystem::template View<dim, Number>;
      using state_type = typename View::state_type;
      using state_type_1d =
          typename HyperbolicSystem::template View<1, Number>::state_type;

      ShuOsher(const HyperbolicSystem &hyperbolic_system,
               const std::string subsection)
          : InitialState<HyperbolicSystem, dim, Number>("shu osher", subsection)
          , hyperbolic_system_(hyperbolic_system)
      {
        primitive_left_[0] = 3.857143;
        primitive_left_[1] = 2.629369;
        if constexpr (Concept::HasEnergyEquation<View>)
          primitive_left_[2] = 10.33333;
        this->add_parameter("primitive state left",
                            primitive_left_,
                            "1d primitive state [rho, u, p] behind the shock");

        position_ = -4.;
        this->add_parameter(
            "position", position_, "Initial position of the shock");

        amplitude_ = 0.2;
        this->add_parameter(
            "amplitude", amplitude_, "Amplitude of the density perturbation");

        wave_number_ = 5.;
        this->add_parameter("wave number",
                            wave_number_,
                            "Wave number of the density perturbation");
      }

      state_type compute(const dealii::Point<dim> &point, Number /*t*/) final
      {
        const auto view = hyperbolic_system_.template view<dim, Number>();

        if (point[0] < position_)
          return view.from_initial_state(primitive_left_);

        state_type_1d primitive;
        primitive[0] = 1. + amplitude_ * std::sin(wave_number_ * point[0]);
        primitive[1] = 0.;
        if constexpr (Concept::HasEnergyEquation<View>)
          primitive[2] = 1.;
        return view.from_initial_state(primitive);
      }

    private:
      const HyperbolicSystem &hyperbolic_system_;

      state_type_1d primitive_left_;
      Number position_;
      Number amplitude_;
      Number wave_number_;
    };
  } // namespace EulerInitialStates
} // namespace ryujin
