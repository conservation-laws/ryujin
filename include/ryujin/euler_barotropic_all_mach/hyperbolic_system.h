//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/euler_barotropic/hyperbolic_system.h>
#include <ryujin/euler_barotropic_all_mach/barotropic_equation_of_state_cutoff.h>

namespace ryujin
{
  namespace EulerBarotropicAllMach
  {
    template <int dim,
              typename Number,
              typename MemorySpace = dealii::MemorySpace::Host>
    class HyperbolicSystemView;

    /**
     * The barotropic Euler equations of
     * EulerBarotropic::HyperbolicSystem with the flux split into an
     * explicit and an implicit part for the all-Mach IMEX scheme, see
     * Section 3.2 of @cite ryujin-2026-9:
     * \f[
     *   \mathbb f(\boldsymbol U) = \begin{pmatrix} 0 \\
     *   \rho^{-1}\boldsymbol m\otimes\boldsymbol m\end{pmatrix}
     *   + \begin{pmatrix} \boldsymbol m \\ \tilde p(\rho)\mathbb I
     *   \end{pmatrix}.
     * \f]
     * The hyperbolic update computes with the restricted pressure law
     * \f$\tilde p\f$ of the CutoffEquationOfState wrapped around the
     * selected equation of state, see Interface::HyperbolicModule and
     * EulerBarotropicAllMach::ParabolicModule for the treatment of the implicit
     * flux.
     *
     * @ingroup EulerBarotropicAllMachEquations
     */
    class HyperbolicSystem : public EulerBarotropic::HyperbolicSystem
    {
    public:
      HyperbolicSystem(const std::string &subsection = "/HyperbolicSystem");

      template <int dim,
                typename Number = double,
                typename MemorySpace = dealii::MemorySpace::Host>
      using View = HyperbolicSystemView<dim, Number, MemorySpace>;

      template <int dim,
                typename Number,
                typename MemorySpace = dealii::MemorySpace::Host>
      auto view() const
      {
        return View<dim, Number, MemorySpace>{*this};
      }

      /**
       * Populate the precomputed values of the state vector, see
       * EulerBarotropic::HyperbolicSystem::fill_precomputed_values(). In
       * addition, the rescaled pressure \f$P(\rho)\f$ and sound speed
       * \f$A(\rho)\f$ of the full pressure law are stored in
       * StateVector::dynamic_precomputed (with ghost values), if the
       * parabolic module has allocated it, see
       * HyperbolicSystemView::n_full_precomputed_values. All five values
       * are computed with a single call into the equation of state per
       * SIMD batch.
       */
      template <typename MemorySpace = dealii::MemorySpace::Host,
                int dim,
                typename ScalarNumber>
      void fill_precomputed_values(
          const Interface::OfflineData<dim, ScalarNumber> &offline_data,
          StateVector<ScalarNumber> &state_vector,
          const bool skip_constrained_dofs = true) const;

    private:
      CutoffEquationOfState cutoff_;

      template <int, typename, typename>
      friend class HyperbolicSystemView;
    };


    /**
     * The view of EulerBarotropicAllMach::HyperbolicSystem: the view of the
     * barotropic system with the implicit flux split off, and access to
     * the full (rescaled) pressure law for the parabolic module.
     *
     * @ingroup EulerBarotropicAllMachEquations
     */
    template <int dim, typename Number, typename MemorySpace>
    class HyperbolicSystemView
        : public EulerBarotropic::HyperbolicSystemView<dim, Number, MemorySpace>
    {
    public:
      using Base =
          EulerBarotropic::HyperbolicSystemView<dim, Number, MemorySpace>;
      using typename Base::ScalarNumber;
      using typename Base::state_type;

      HyperbolicSystemView(const HyperbolicSystem &hyperbolic_system)
          : Base(hyperbolic_system)
          , cutoff_(&hyperbolic_system.cutoff_)
      {
      }

      /**
       * The mass flux and the pressure are integrated implicitly.
       */
      static constexpr bool have_implicit_flux = true;

      /**
       * Given states @p U_i and @p U_j compute the divergence of the
       * explicit flux \f$-(\mathbb f^e(\boldsymbol U_i) + \mathbb
       * f^e(\boldsymbol U_j))\cdot\boldsymbol c_{ij}\f$ with \f$\mathbb
       * f^e = (0, \rho^{-1}\boldsymbol m\otimes\boldsymbol m)\f$.
       */
      DEAL_II_HOST_DEVICE state_type
      explicit_flux_divergence(const state_type &U_i,
                               const state_type &U_j,
                               const dealii::Tensor<1, dim, Number> &c_ij) const
      {
        auto f_ij = add(this->f(U_i, Number(0.)), this->f(U_j, Number(0.)));
        f_ij[0] = dealii::Tensor<1, dim, Number>();
        return -contract(f_ij, c_ij);
      }

      /**
       * @name Host-only access to the full pressure law
       */
      //@{

      /**
       * Return the reference Mach number \f$\varepsilon\f$.
       */
      ScalarNumber mach_number() const
      {
        return ScalarNumber(cutoff_->mach_number());
      }

      /**
       * The number of values of the full pressure law stored in
       * StateVector::dynamic_precomputed: the rescaled pressure
       * \f$P(\rho)\f$ (index 0) and sound speed \f$A(\rho)\f$ (index 1).
       */
      static constexpr unsigned int n_full_precomputed_values = 2;

      /**
       * Return the rescaled pressure \f$P(\rho)\f$ of the selected
       * equation of state.
       */
      Number full_pressure(const Number &rho) const
      {
        return apply(rho, [&](double r) { return cutoff_->full_pressure(r); });
      }

      /**
       * Return the rescaled sound speed \f$A(\rho)\f$ of the selected
       * equation of state.
       */
      Number full_speed_of_sound(const Number &rho) const
      {
        return apply(rho,
                     [&](double r) { return cutoff_->full_speed_of_sound(r); });
      }

      //@}

      /**
       * Apply boundary conditions, see
       * EulerBarotropic::HyperbolicSystemView::apply_boundary_conditions().
       *
       * The dynamic boundary conditions use the Riemann invariants of the
       * full system, i.e., the sound speed full_speed_of_sound(). The
       * Riemann invariants of the restricted pressure would turn a
       * velocity mismatch at the boundary into a density perturbation of
       * order one, which is ill-prepared at low Mach numbers.
       *
       * @note Dynamic boundary conditions are only available on the host.
       */
      template <typename Lambda>
      DEAL_II_HOST_DEVICE state_type
      apply_boundary_conditions(dealii::types::boundary_id id,
                                const state_type &U,
                                const dealii::Tensor<1, dim, Number> &normal,
                                const Lambda &get_dirichlet_data) const
      {
        if (id != Boundary::dynamic)
          return Base::apply_boundary_conditions(
              id, U, normal, get_dirichlet_data);

        if constexpr (std::is_same_v<MemorySpace, dealii::MemorySpace::Host>) {
          const auto A = [&](const double rho) {
            return double(full_speed_of_sound(Number(rho)));
          };
          return Base::dynamic_boundary_conditions(
              U, normal, get_dirichlet_data, A);
        } else {
          Assert(false, dealii::ExcNotImplemented());
          return U;
        }
      }

    private:
      template <typename F>
      Number apply(const Number &rho, const F &f) const
      {
        if constexpr (std::is_same_v<ScalarNumber, Number>) {
          return ScalarNumber(f(rho));
        } else {
          Number result;
          for (unsigned int k = 0; k < Number::size(); ++k)
            result[k] = ScalarNumber(f(rho[k]));
          return result;
        }
      }

      /* Only valid (and dereferenced) on the host: */
      const CutoffEquationOfState *cutoff_;
    };


    /*
     * -------------------------------------------------------------------------
     * Inline definitions
     * -------------------------------------------------------------------------
     */


    inline HyperbolicSystem::HyperbolicSystem(const std::string &subsection)
        : EulerBarotropic::HyperbolicSystem(subsection)
        , cutoff_(subsection)
    {
      /*
       * The cutoff parameters are parsed after the parameters of the base
       * class, which select the equation of state:
       */
      const auto update = [this] {
        Assert(selected_barotropic_equation_of_state_ != &cutoff_,
               dealii::ExcInternalError());
        problem_name_ = "Compressible Euler equations (" +
                        selected_barotropic_equation_of_state_->name() +
                        " EOS, all-Mach barotropic)";
        cutoff_.reinit(*selected_barotropic_equation_of_state_);
        selected_barotropic_equation_of_state_ = &cutoff_;
      };

      cutoff_.parse_parameters_call_back.connect(update);
      update();
    }


    template <typename MemorySpace, int dim, typename ScalarNumber>
    inline void HyperbolicSystem::fill_precomputed_values(
        const Interface::OfflineData<dim, ScalarNumber> &offline_data,
        StateVector<ScalarNumber> &state_vector,
        const bool skip_constrained_dofs) const
    {
      using HostSpace = dealii::MemorySpace::Host;
      using ScalarView = HyperbolicSystemView<dim, ScalarNumber, HostSpace>;
      constexpr auto n_full = ScalarView::n_full_precomputed_values;

      const unsigned int n_internal = offline_data.n_locally_internal();
      const unsigned int n_owned = offline_data.n_locally_owned();

      auto &U = state_vector.state;
      auto &precomputed = state_vector.precomputed;
      auto &full = state_vector.dynamic_precomputed;
      const bool have_full = (full.size() == n_full);

      /*
       * Calling into the equation of state is only possible on the host
       * memory space, see
       * EulerBarotropic::HyperbolicSystem::fill_precomputed_values(). The
       * values of the full pressure law are only used on the host by the
       * parabolic module.
       */

      constexpr bool transfer =
          have_separate_memory_spaces &&
          !std::is_same_v<MemorySpace, dealii::MemorySpace::Host>;

      [[maybe_unused]] const bool host_resident =
          U.template is_resident<HostSpace>();

      if constexpr (transfer) {
        U.template copy_to_memory_space<HostSpace>();
        precomputed.template move_to_memory_space<HostSpace>();
      }

      if (have_full)
        for (auto &it : full)
          it.template move_to_memory_space<HostSpace>();

      {
        const auto sparsity_simd_view =
            offline_data.sparsity_pattern().template view<HostSpace>();

        const auto U_view =
            std::as_const(U)
                .template view<ScalarView::problem_dimension, HostSpace>();
        const auto precomputed_view =
            precomputed
                .template view<ScalarView::n_precomputed_values, HostSpace>();

        auto *const P_data =
            have_full ? full[0].deal_ii_vector().begin() : nullptr;
        auto *const A_data =
            have_full ? full[1].deal_ii_vector().begin() : nullptr;

        const auto hyperbolic_system_views =
            make_select_view<dim, ScalarNumber, HostSpace>(*this);

        const auto body = [=](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);
          using View = HyperbolicSystemView<dim, T, HostSpace>;
          using precomputed_type = typename View::precomputed_type;

          const unsigned int row_length = sparsity_simd_view.row_length(i);
          if (skip_constrained_dofs && row_length == 1)
            return;

          const auto view = hyperbolic_system_views.template view<T>();

          const auto U_i = U_view.template read_tensor<T>(i);
          const auto rho_i = view.density(U_i);

          /* A single call into the equation of state: */
          const auto [e_i, p_i, a_i] = view.beos_evaluate(rho_i);

          const precomputed_type prec_i{e_i, p_i, a_i};
          precomputed_view.template write_tensor<T>(prec_i, i);

          if (have_full) {
            const auto P_i = view.full_pressure(rho_i);
            const auto A_i = view.full_speed_of_sound(rho_i);
            if constexpr (std::is_same_v<T, ScalarNumber>) {
              P_data[i] = P_i;
              A_data[i] = A_i;
            } else {
              P_i.store(P_data + i);
              A_i.store(A_data + i);
            }
          }
        };

        loop<HostSpace, ScalarNumber>(
            "hyperbolic_kernel_01b", body, 0, n_internal, n_owned);
      }

      if (have_full)
        for (auto &it : full)
          it.deal_ii_vector().update_ghost_values();

      if constexpr (transfer) {
        /* Drop the (now stale) host mirror unless it was resident before: */
        if (!host_resident)
          U.template move_to_memory_space<MemorySpace>();
        precomputed.template move_to_memory_space<MemorySpace>();
      }
    }
  } // namespace EulerBarotropicAllMach
} // namespace ryujin
