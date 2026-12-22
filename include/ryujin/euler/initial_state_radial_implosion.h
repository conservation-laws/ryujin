//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2022 - 2025 by the ryujin authors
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
     *
     * @ingroup EulerEquations
     */

    template <typename HyperbolicSystem, int dim, typename Number>
    class RadialImplosion : public InitialState<HyperbolicSystem, dim, Number>
    {
    public:
      using View = typename HyperbolicSystem::template View<dim, Number>;
      using state_type = typename View::state_type;
      using state_type_1d =
          typename HyperbolicSystem::template View<1, Number>::state_type;

      RadialImplosion(const HyperbolicSystem &hyperbolic_system,
                      const std::string &subsection)
          : InitialState<HyperbolicSystem, dim, Number>("radial implosion",
                                                        subsection)
          , hyperbolic_system_(hyperbolic_system)
      {
        mach_number_ = 1.0;
        if constexpr (!Concept::HasMachNumber<View>) {
          this->add_parameter(
              "mach number",
              mach_number_,
              "Mach number scaling for the density perturbation.");
        }
      }

      auto compute(const dealii::Point<dim> &point, Number /*t*/)
          -> state_type final
      {
        const auto view = hyperbolic_system_.template view<dim, Number>();

        AssertThrow(
            !Concept::HasEnergyEquation<View>,
            dealii::ExcMessage(
                "Radial Implosion has not been implemented for full Euler."));

        if constexpr (Concept::HasMachNumber<View>) {
          mach_number_ = view.mach_number();
        }


        state_type result;
        const Number r = point.norm();
        const Number r_square = point.norm_square();
        const auto beta = std::max(Number(0), Number(1.) - r) *
                          (Number(1.0) - std::exp(-16 * r_square));

        /* indicator functions */
        const Number rho_indicator =
            (r_square <= Number(.25)) ? Number(1.) : Number(0.);
        const auto velocity_indicator = (r > Number(1.e-15));

        /* Define initial states */
        const auto rho =
            Number(1.) + mach_number_ * mach_number_ * rho_indicator;
        const auto u =
            (velocity_indicator) ? -(point[0] * beta / (rho * r)) : Number(0.);
        const auto v = ((velocity_indicator) && (dim > 1))
                           ? -(point[1] * beta / (rho * r))
                           : Number(0.);

        result[0] = rho;
        result[1] = rho * u;

        if (dim >= 2) {
          result[2] = rho * v;
        }

        return result;
      }

    private:
      const HyperbolicSystem &hyperbolic_system_;

      double mach_number_;
    };
  } // namespace EulerInitialStates
} // namespace ryujin
