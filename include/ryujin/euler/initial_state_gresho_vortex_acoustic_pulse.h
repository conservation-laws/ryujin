//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/concept/euler_view.h>
#include <ryujin/euler/initial_state_gresho_vortex.h>
#include <ryujin/typed/initial_state.h>

#include <limits>
#include <utility>

namespace ryujin
{
  namespace EulerInitialStates
  {
    /**
     * The Gresho vortex of GreshoVortex, centered at the origin, crossed
     * by a planar acoustic pulse, a variant of the test of
     * @cite HopeCollinsDiMare2023.
     *
     * The pulse is a linearized right running simple wave with the profile
     * \f$g(x) = a\exp(-(x-x_0)^2/(2\sigma^2))\f$ that adds \f$g\f$ to the
     * velocity component \f$v_1\f$, \f$g/A\f$ to the density and
     * \f$Ag\f$ to the pressure, where \f$A\f$ denotes the sound speed of
     * the background state \f$\rho = 1\f$, \f$p = p_0 + p_1(\infty)\f$.
     *
     * For a system with an energy equation the vortex is the one of
     * GreshoVortex: \f$\rho = 1\f$ and \f$p = p_0 + p_1(r)\f$ with
     * \f$p_0 = 1/(\gamma M^2) - 1/2\f$, and \f$A^2 = \gamma(p_0 +
     * p_1(\infty))\f$. For a barotropic system with pressure law
     * \f$P\f$ the density of the vortex is well prepared, \f$P(\rho_v) =
     * P(1) + p_1(r) - p_1(\infty)\f$, and \f$A = P'(1)^{1/2}\f$. If the
     * system restricts its pressure law, \f$P\f$ is the full pressure
     * law, see Concept::HasFullPressure. The
     * density perturbation of the pulse is of size \f$\mathcal{O}(M)\f$
     * (ill-prepared data).
     *
     * The constant advection velocity \f$v_0\f$ allows to compensate the
     * mean velocity of the pulse in a periodic domain, which otherwise
     * advects the vortex.
     *
     * @note The @p t argument is ignored. This class always returns the
     * initial configuration.
     *
     * @ingroup EulerEquations
     */
    template <typename HyperbolicSystem, int dim, typename Number>
    class GreshoVortexAcousticPulse
        : public InitialState<HyperbolicSystem, dim, Number>
    {
    public:
      using View = typename HyperbolicSystem::template View<dim, Number>;
      using state_type = typename View::state_type;

      GreshoVortexAcousticPulse(const HyperbolicSystem &hyperbolic_system,
                                const std::string &subsection)
          : InitialState<HyperbolicSystem, dim, Number>(
                "gresho vortex acoustic pulse", subsection)
          , hyperbolic_system_(hyperbolic_system)
      {
        gamma_ = 1.4;
        mach_number_ = 0.001;
        if constexpr (Concept::HasEnergyEquation<View>) {
          if constexpr (!Concept::HasGamma<View>) {
            this->add_parameter("gamma", gamma_, "The ratio of specific heats");
          }
          if constexpr (!Concept::HasMachNumber<View>) {
            this->add_parameter("mach number",
                                mach_number_,
                                "Maximal Mach number of the vortex");
          }
        }

        advection_velocity_ = 0.;
        this->add_parameter("advection velocity",
                            advection_velocity_,
                            "Advection velocity v_0 in x direction");

        pulse_amplitude_ = 1.;
        this->add_parameter("pulse amplitude",
                            pulse_amplitude_,
                            "Peak velocity a of the acoustic pulse");

        pulse_position_ = -0.6;
        this->add_parameter("pulse position",
                            pulse_position_,
                            "Initial position x_0 of the acoustic pulse");

        pulse_width_ = 0.1;
        this->add_parameter(
            "pulse width", pulse_width_, "Width sigma of the acoustic pulse");
      }

      state_type compute(const dealii::Point<dim> &point, Number /*t*/) final
      {
        AssertThrow(dim > 1, dealii::ExcNotImplemented());

        const auto view = hyperbolic_system_.template view<dim, Number>();

        if constexpr (Concept::HasGamma<View>) {
          gamma_ = view.gamma();
        }

        if constexpr (Concept::HasMachNumber<View>) {
          mach_number_ = view.mach_number();
        }

        state_type primitive_state;

        if constexpr (dim > 1) {
          const Number x = point[0];
          const Number y = point[1];
          const Number r = std::sqrt(x * x + y * y);

          const auto [u_phi, p_1] = gresho_vortex_profile(r);
          const Number p_1_inf = gresho_vortex_profile(Number(1.)).second;

          const Number xi = (x - pulse_position_) / pulse_width_;
          const Number g = pulse_amplitude_ * std::exp(Number(-0.5) * xi * xi);

          primitive_state[1] = g + advection_velocity_;
          if (r > Number(0.)) {
            primitive_state[1] -= u_phi * y / r;
            primitive_state[2] = u_phi * x / r;
          }

          if constexpr (Concept::HasEnergyEquation<View>) {
            const Number p_0 =
                Number(1.) / (gamma_ * mach_number_ * mach_number_) -
                Number(0.5);
            const Number A = std::sqrt(gamma_ * (p_0 + p_1_inf));
            primitive_state[0] = Number(1.) + g / A;
            primitive_state[dim + 1] = p_0 + p_1 + A * g;

          } else {
            const auto rho = well_prepared_density(view, p_1 - p_1_inf);
            primitive_state[0] =
                rho + g / pressure_law(view, Number(1.)).second;
          }
        }

        return view.from_initial_state(primitive_state);
      }

    private:
      /**
       * Return the pressure \f$P(\rho)\f$ and the sound speed
       * \f$A(\rho)\f$ of a barotropic system.
       */
      static std::pair<Number, Number> pressure_law(const View &view,
                                                    const Number rho)
      {
        if constexpr (Concept::HasFullPressure<View>)
          return {view.full_pressure(rho), view.full_speed_of_sound(rho)};
        else
          return {view.beos_pressure(rho), view.beos_speed_of_sound(rho)};
      }


      /**
       * Solve \f$P(\rho) = P(1) + \pi\f$ for the pressure law \f$P\f$ of a
       * barotropic system with Newton's method.
       */
      static Number well_prepared_density(const View &view, const Number pi)
      {
        constexpr Number tolerance =
            100. * std::numeric_limits<Number>::epsilon();

        const Number p_target = pressure_law(view, Number(1.)).first + pi;
        Number rho = Number(1.);
        for (unsigned int k = 0;; ++k) {
          const auto [p, a] = pressure_law(view, rho);
          const Number update = (p - p_target) / (a * a);
          rho -= update;
          if (std::abs(update) <= tolerance * rho)
            return rho;
          AssertThrow(k < 20,
                      dealii::ExcMessage("Newton's method for the density "
                                         "of the vortex did not converge"));
        }
      }

      const HyperbolicSystem &hyperbolic_system_;

      Number gamma_;
      Number mach_number_;
      Number advection_velocity_;
      Number pulse_amplitude_;
      Number pulse_position_;
      Number pulse_width_;
    };
  } // namespace EulerInitialStates
} // namespace ryujin
