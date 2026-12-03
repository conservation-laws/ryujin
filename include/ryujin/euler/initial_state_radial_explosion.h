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
     * A low Mach number explosion: the density \f$\rho = 1 +
     * \varepsilon^2\f$ in the ball of radius \f$1/2\f$ and \f$\rho = 1\f$
     * outside, together with the radial momentum
     * \f[
     *   \boldsymbol m = -\max(0, 1-r)\,\big(1-e^{-16r^2}\big)\,
     *   \frac{\boldsymbol x}{r}.
     * \f]
     * For a system with an energy equation the state is isentropic with
     * the pressure \f$p = \rho^\gamma/\varepsilon^2\f$, i.e., the
     * rescaled pressure law \f$p = \rho^\gamma\f$ of an isentropic gas.
     *
     * @note The @p t argument is ignored. This class always returns the
     * initial configuration.
     *
     * @ingroup EulerEquations
     */
    template <typename HyperbolicSystem, int dim, typename Number>
    class RadialExplosion : public InitialState<HyperbolicSystem, dim, Number>
    {
    public:
      using View = typename HyperbolicSystem::template View<dim, Number>;
      using state_type = typename View::state_type;

      RadialExplosion(const HyperbolicSystem &hyperbolic_system,
                      const std::string &subsection)
          : InitialState<HyperbolicSystem, dim, Number>("radial explosion",
                                                        subsection)
          , hyperbolic_system_(hyperbolic_system)
      {
        gamma_ = 1.4;
        if constexpr (Concept::HasEnergyEquation<View>) {
          if constexpr (!Concept::HasGamma<View>) {
            this->add_parameter("gamma", gamma_, "The ratio of specific heats");
          }
        }

        mach_number_ = 1.;
        if constexpr (!Concept::HasMachNumber<View>) {
          this->add_parameter("mach number",
                              mach_number_,
                              "Mach number epsilon of the perturbation");
        }
      }

      state_type compute(const dealii::Point<dim> &point, Number /*t*/) final
      {
        const auto view = hyperbolic_system_.template view<dim, Number>();

        if constexpr (Concept::HasGamma<View>) {
          gamma_ = view.gamma();
        }

        if constexpr (Concept::HasMachNumber<View>) {
          mach_number_ = view.mach_number();
        }

        const Number r = point.norm();
        const Number beta = std::max(Number(0.), Number(1.) - r) *
                            (Number(1.) - std::exp(Number(-16.) * r * r));

        state_type primitive_state;
        const Number eps2 = mach_number_ * mach_number_;
        const Number rho = Number(1.) + (r <= Number(0.5) ? eps2 : Number(0.));
        primitive_state[0] = rho;

        if (r > Number(0.))
          for (unsigned int d = 0; d < dim; ++d)
            primitive_state[1 + d] = -beta * point[d] / (rho * r);

        if constexpr (Concept::HasEnergyEquation<View>)
          primitive_state[dim + 1] = std::pow(rho, gamma_) / eps2;

        return view.from_initial_state(primitive_state);
      }

    private:
      const HyperbolicSystem &hyperbolic_system_;

      Number gamma_;
      Number mach_number_;
    };
  } // namespace EulerInitialStates
} // namespace ryujin
