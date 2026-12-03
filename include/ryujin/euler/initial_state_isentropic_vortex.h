//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2022 - 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/base/simd.h>
#include <ryujin/concept/euler_view.h>
#include <ryujin/typed/initial_state.h>

namespace ryujin
{
  namespace EulerInitialStates
  {
    /**
     * The isentropic vortex.
     *
     * An analytic solution for the compressible Euler equations.
     *
     * The parameter \f$\varepsilon\f$ (<code>mach number</code>) scales the
     * vortex strength \f$\beta\f$ and the advection velocity: the
     * velocity is then of order \f$\varepsilon\f$, and the density and
     * pressure fluctuations are of order \f$\varepsilon^2\f$. For
     * \f$\varepsilon\to0\f$ this is a well-prepared solution in the low
     * Mach number regime.
     *
     * @note This class returns the analytic solution as a function of time
     * @p t and position @p x.
     *
     * @ingroup EulerEquations
     */
    template <typename HyperbolicSystem, int dim, typename Number>
    class IsentropicVortex : public InitialState<HyperbolicSystem, dim, Number>
    {
    public:
      using View = typename HyperbolicSystem::template View<dim, Number>;
      using state_type = typename View::state_type;

      IsentropicVortex(const HyperbolicSystem &hyperbolic_system,
                       const std::string subsection)
          : InitialState<HyperbolicSystem, dim, Number>("isentropic vortex",
                                                        subsection)
          , hyperbolic_system_(hyperbolic_system)
      {
        gamma_ = 1.4;
        if constexpr (!Concept::HasGamma<View>) {
          this->add_parameter("gamma", gamma_, "The ratio of specific heats");
        }

        advection_velocity_ = 2.0;
        this->add_parameter("advection velocity",
                            advection_velocity_,
                            "Advection velocity in x direction");

        beta_ = 5.0;
        this->add_parameter("beta", beta_, "vortex strength beta");

        mach_number_ = 1.0;
        if constexpr (!Concept::HasMachNumber<View>) {
          this->add_parameter("mach number",
                              mach_number_,
                              "low Mach number scaling of vortex strength and "
                              "advection velocity");
        }
      }

      state_type compute(const dealii::Point<dim> &point, Number t) final
      {
        const auto view = hyperbolic_system_.template view<dim, Number>();

        if constexpr (Concept::HasGamma<View>) {
          gamma_ = view.gamma();
        }

        if constexpr (Concept::HasMachNumber<View>) {
          mach_number_ = view.mach_number();
        }

        /* In 3D we simply project onto the 2d plane: */
        dealii::Point<2> point_bar;
        point_bar[0] = point[0] - mach_number_ * advection_velocity_ * t;
        point_bar[1] = point[1];

        const Number r_square = Number(point_bar.norm_square());

        const Number factor = mach_number_ * beta_ / Number(2. * M_PI) *
                              exp(Number(0.5) - Number(0.5) * r_square);

        const Number T = Number(1.) - (gamma_ - Number(1.)) /
                                          (Number(2.) * gamma_) * factor *
                                          factor;

        const Number u =
            mach_number_ * advection_velocity_ - factor * Number(point_bar[1]);
        const Number v = factor * Number(point_bar[0]);

        const Number rho = ryujin::pow(T, Number(1.) / (Number(gamma_ - 1.)));
        const Number p = ryujin::pow(rho, Number(gamma_));
        const Number E =
            p / (gamma_ - Number(1.)) + Number(0.5) * rho * (u * u + v * v);

        AssertThrow(dim > 1, dealii::ExcNotImplemented());

        state_type result;
        result[0] = rho;
        result[1] = rho * u;
        if constexpr (dim >= 2)
          result[2] = rho * v;
        if constexpr (Concept::HasEnergyEquation<View>)
          result[dim + 1] = E;

        return result;
      }

    private:
      const HyperbolicSystem &hyperbolic_system_;

      Number gamma_;
      Number advection_velocity_;
      Number beta_;
      Number mach_number_;
    };
  } // namespace EulerInitialStates
} // namespace ryujin
