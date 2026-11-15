//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/base/convenience_macros.h>
#include <ryujin/base/patterns_conversion.h>
#include <ryujin/euler_barotropic/barotropic_equation_of_state.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace ryujin
{
  namespace EulerBarotropicAllMach
  {
    /**
     * The continuation of the pressure law above the cutoff density, see
     * CutoffEquationOfState.
     *
     * @ingroup EulerBarotropicAllMachEquations
     */
    enum class Continuation : std::uint8_t {
      /**
       * Isothermal continuation \f$\tilde p = c^2\rho\f$ with \f$c^2 =
       * P(\rho^\ast)/\rho^\ast\f$: the pressure is continuous, the sound
       * speed drops from \f$a_{\max}\f$ to \f$c\f$, see
       * @cite ryujin-2026-9, Eq. (4.6).
       */
      isothermal,

      /**
       * Linear continuation \f$\tilde p = P(\rho^\ast) +
       * a_{\max}^2(\rho-\rho^\ast)\f$: pressure and sound speed are
       * continuous.
       */
      constant_sound_speed,
    };
  } // namespace EulerBarotropicAllMach
} // namespace ryujin

#ifndef DOXYGEN
DECLARE_ENUM(
    ryujin::EulerBarotropicAllMach::Continuation,
    LIST({ryujin::EulerBarotropicAllMach::Continuation::isothermal,
          "isothermal"},
         {ryujin::EulerBarotropicAllMach::Continuation::constant_sound_speed,
          "constant sound speed"}, ));
#endif

namespace ryujin
{
  namespace EulerBarotropicAllMach
  {
    /**
     * The restricted pressure law of the all-Mach splitting, see
     * @cite ryujin-2026-9, Section 4.2.1.
     *
     * Given a barotropic equation of state with pressure \f$p\f$, sound
     * speed \f$a\f$ and specific internal energy \f$e\f$, and the
     * reference Mach number \f$\varepsilon\f$ we use the rescaled
     * quantities \f$P = p/\varepsilon^2\f$, \f$A = a/\varepsilon\f$ and
     * \f$E = e/\varepsilon^2\f$. The cutoff density \f$\rho^\ast\f$ is
     * given by \f$A(\rho^\ast) = a_{\max}\f$. Below \f$\rho^\ast\f$ the
     * restricted law is \f$(\tilde p,\tilde a,\tilde e) = (P,A,E)\f$;
     * above it continues as selected by the Continuation parameter, with
     * \f$\tilde e\f$ the integral of \f$\tilde p/\rho^2\f$. If
     * \f$A(0)\ge a_{\max}\f$ the cutoff applies everywhere and
     * \f$\tilde p = a_{\max}^2\rho\f$.
     *
     * The sound speed returned by speed_of_sound() enters the wave speed
     * estimate. It is bounded from below by the physical sound speed
     * \f$a = \varepsilon A\f$.
     *
     * The sound speed of the underlying law has to be nondecreasing in
     * \f$\rho\f$.
     *
     * @ingroup EulerBarotropicAllMachEquations
     */
    class CutoffEquationOfState final : public BarotropicEquationOfState
    {
    public:
      CutoffEquationOfState(const std::string &subsection)
          : BarotropicEquationOfState("cutoff", subsection)
      {
        a_max_ = 1.e300;
        add_parameter(
            "a max", a_max_, "Cutoff of the rescaled sound speed a / epsilon");

        mach_number_ = 1.;
        add_parameter("mach number",
                      mach_number_,
                      "Reference Mach number epsilon. Pressure, sound speed "
                      "and internal energy are rescaled with 1 / epsilon^2, "
                      "1 / epsilon and 1 / epsilon^2");

        continuation_ = Continuation::isothermal;
        add_parameter("continuation",
                      continuation_,
                      "Continuation of the pressure law above the cutoff "
                      "density. Valid names: isothermal, constant sound speed");
      }

      /**
       * Set the underlying equation of state @p law and compute the
       * cutoff density.
       */
      void reinit(const BarotropicEquationOfState &law);

      double specific_internal_energy(double rho) const final;

      double pressure(double rho) const final;

      double speed_of_sound(double rho) const final;

      /**
       * Return the restricted specific internal energy, pressure, and
       * sound speed with a single call into the underlying equation of
       * state.
       */
      std::array<double, 3> thermodynamic_quantities(double rho) const final;

      /**
       * Return the rescaled pressure \f$P(\rho) = p(\rho)/\varepsilon^2\f$
       * of the underlying law.
       */
      double full_pressure(double rho) const
      {
        return beos_->pressure(rho) / (mach_number_ * mach_number_);
      }

      /**
       * Return the rescaled sound speed \f$A(\rho) =
       * a(\rho)/\varepsilon\f$ of the underlying law.
       */
      double full_speed_of_sound(double rho) const
      {
        return beos_->speed_of_sound(rho) / mach_number_;
      }

      ACCESSOR_READ_ONLY(mach_number)

    private:
      /**
       * The restricted pressure and sound speed (without the lower bound
       * \f$\varepsilon A\f$).
       */
      std::pair<double, double> restricted(double rho) const;

      double a_max_;
      double mach_number_;
      Continuation continuation_;

      const BarotropicEquationOfState *beos_ = nullptr;
      double rho_star_;
      double p_star_;
      double e_star_;
    };


    /*
     * -------------------------------------------------------------------------
     * Inline definitions
     * -------------------------------------------------------------------------
     */


    inline void
    CutoffEquationOfState::reinit(const BarotropicEquationOfState &law)
    {
      AssertThrow(mach_number_ > 0.,
                  dealii::ExcMessage("The mach number has to be positive."));
      beos_ = &law;

      const auto A = [&](double rho) { return full_speed_of_sound(rho); };

      /* Refuse laws with a decreasing sound speed: */
      for (int k = -40; k < 40; ++k) {
        const double rho = std::pow(10., k / 4.);
        AssertThrow(A(rho) <= A(std::pow(10., (k + 1) / 4.)) * (1. + 1.e-12),
                    dealii::ExcMessage(
                        "The all-Mach cutoff requires an equation of state "
                        "with nondecreasing sound speed."));
      }

      if (A(0.) >= a_max_) {
        /* The cutoff applies everywhere: */
        rho_star_ = 0.;
      } else {
        /* Bracket and bisect A(rho_star) = a_max: */
        double lower = 0.;
        double upper = 1.;
        while (A(upper) <= a_max_ && upper < 1.e300)
          upper *= 2.;

        if (A(upper) <= a_max_) {
          /* The cutoff never applies: */
          rho_star_ = std::numeric_limits<double>::infinity();
          return;
        }

        while (upper - lower > 1.e-15 * upper) {
          const double mid = 0.5 * (lower + upper);
          (A(mid) > a_max_ ? upper : lower) = mid;
        }
        rho_star_ = lower;
      }

      if (rho_star_ > 0.) {
        p_star_ = full_pressure(rho_star_);
        e_star_ = law.specific_internal_energy(rho_star_) /
                  (mach_number_ * mach_number_);
      }
    }


    inline std::pair<double, double>
    CutoffEquationOfState::restricted(double rho) const
    {
      if (rho <= rho_star_)
        return {full_pressure(rho), full_speed_of_sound(rho)};

      if (rho_star_ == 0.)
        return {a_max_ * a_max_ * rho, a_max_};

      if (continuation_ == Continuation::isothermal) {
        const double c2 = p_star_ / rho_star_;
        return {c2 * rho, std::sqrt(c2)};
      }

      return {p_star_ + a_max_ * a_max_ * (rho - rho_star_), a_max_};
    }


    inline double
    CutoffEquationOfState::specific_internal_energy(double rho) const
    {
      const double eps2 = mach_number_ * mach_number_;

      if (rho <= rho_star_)
        return beos_->specific_internal_energy(rho) / eps2;

      if (rho_star_ == 0.)
        return a_max_ * a_max_ * std::log(rho);

      if (continuation_ == Continuation::isothermal)
        return e_star_ + p_star_ / rho_star_ * std::log(rho / rho_star_);

      const double a2 = a_max_ * a_max_;
      return e_star_ +
             (p_star_ - a2 * rho_star_) * (1. / rho_star_ - 1. / rho) +
             a2 * std::log(rho / rho_star_);
    }


    inline double CutoffEquationOfState::pressure(double rho) const
    {
      return restricted(rho).first;
    }


    inline double CutoffEquationOfState::speed_of_sound(double rho) const
    {
      return std::max(restricted(rho).second, beos_->speed_of_sound(rho));
    }


    inline std::array<double, 3>
    CutoffEquationOfState::thermodynamic_quantities(double rho) const
    {
      if (rho > rho_star_) {
        const auto [p, a] = restricted(rho);
        return {specific_internal_energy(rho),
                p,
                std::max(a, beos_->speed_of_sound(rho))};
      }

      /* Below the cutoff density the rescaled underlying law applies: */
      const auto [e, p, a] = beos_->thermodynamic_quantities(rho);
      const double eps2 = mach_number_ * mach_number_;
      return {e / eps2, p / eps2, std::max(a / mach_number_, a)};
    }

  } // namespace EulerBarotropicAllMach
} // namespace ryujin
