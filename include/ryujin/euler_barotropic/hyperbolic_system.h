//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2020 - 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/base/convenience_macros.h>
#include <ryujin/base/gpu.h>
#include <ryujin/base/loop.h>
#include <ryujin/base/patterns_conversion.h>
#include <ryujin/base/simd.h>
#include <ryujin/discretization/discretization.h>
#include <ryujin/euler_barotropic/barotropic_equation_of_state_library.h>
#include <ryujin/interface/hyperbolic_system.h>
#include <ryujin/interface/offline_data.h>
#include <ryujin/linear_algebra/multicomponent_vector.h>
#include <ryujin/linear_algebra/state_vector.h>

#include <deal.II/base/memory_space.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/tensor.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace ryujin
{
  namespace EulerBarotropic
  {
    template <int dim,
              typename Number,
              typename MemorySpace = dealii::MemorySpace::Host>
    class HyperbolicSystemView;

    /**
     * The compressible Euler equations of gas dynamics. Specialized
     * implementation for a subclass of barotropic equations of state where
     * the pressure, internal energy and entropies are a function of the
     * density. We use a specialied Riemann solver, entropy viscosity
     * commutator, and limiter for this class of equations.
     *
     * We have a (1 + dim) dimensional state space \f$[\rho, \textbf m]\f$,
     * where \f$\rho\f$ denotes the density, \f$\textbf m\f$ is the
     * momentum.
     *
     * @ingroup EulerBarotropicEquations
     */
    class HyperbolicSystem : public Interface::HyperbolicSystem
    {
    public:
      /**
       * A structure holding all runtime parameters of the hyperbolic
       * system.
       */
      struct Parameters {
        double reference_density;
        double vacuum_state_relaxation_small;
        double vacuum_state_relaxation_large;
      };

      /**
       * Constructor.
       */
      HyperbolicSystem(const std::string &subsection = "/HyperbolicSystem");

      /**
       * Alias for the view on the hyperbolic system for a given dimension @p
       * dim, choice of number type @p Number, and memory space @p
       * MemorySpace.
       */
      template <int dim,
                typename Number = double,
                typename MemorySpace = dealii::MemorySpace::Host>
      using View = HyperbolicSystemView<dim, Number, MemorySpace>;

      /**
       * Return a view on the Hyperbolic System for a given dimension @p
       * dim and choice of number type @p Number (which can be a scalar
       * float, or double, as well as a VectorizedArray holding packed
       * scalars. The optional @p MemorySpace template parameter selects
       * whether the view is intended for the host or device memory space.
       */
      template <int dim,
                typename Number,
                typename MemorySpace = dealii::MemorySpace::Host>
      auto view() const
      {
        return View<dim, Number, MemorySpace>{*this};
      }

      /**
       * Part of step 1 of the hyperbolic update step: Compute "precomputed
       * values" and fill into the state vector.
       *
       * @note The method does not update the ghost range of the state
       * vector. The precomputed part has to be synchronized by explicitly
       * calling the update ghost values function.
       *
       * @note The precomputed values are computed with the selected
       * barotropic equation of state on the host memory space. If @p
       * MemorySpace is the default (device) memory space the state vector
       * is thus temporarily transferred to the host memory space.
       */
      template <typename MemorySpace = dealii::MemorySpace::Host,
                int dim,
                typename ScalarNumber>
      void fill_precomputed_values(
          const Interface::OfflineData<dim, ScalarNumber> &offline_data,
          StateVector<ScalarNumber> &state_vector,
          const bool skip_constrained_dofs = true) const;

    protected:
      const BarotropicEquationOfState *selected_barotropic_equation_of_state_ =
          nullptr;

    private:
      /**
       * @name Internal fields, methods, and friends
       */
      //@{

      /**
       * Select the barotropic equation of state and update the problem
       * name.
       */
      void update_parameters();

      Mirrored<Parameters> parameters_;

      std::string barotropic_equation_of_state_;

      std::vector<std::unique_ptr<BarotropicEquationOfState>>
          barotropic_equation_of_state_list_;

      template <int, typename, typename>
      friend class HyperbolicSystemView;

      //@}
    }; /* HyperbolicSystem */


    /**
     * A view of the HyperbolicSystem that makes methods available for a
     * given dimension @p dim and choice of number type @p Number (which
     * can be a scalar float, or double, as well as a VectorizedArray
     * holding packed scalars.
     *
     * Intended usage:
     * ```
     * HyperbolicSystem hyperbolic_system;
     * const auto view = hyperbolic_system.template view<dim, Number>();
     * const auto flux_i = view.flux_contribution(...);
     * const auto flux_j = view.flux_contribution(...);
     * const auto flux_ij = view.flux_divergence(flux_i, flux_j, c_ij);
     * // etc.
     * ```
     *
     * @note This class is designed to be copied by value into computation
     * loops with access to either the host or device memory space.
     *
     * @ingroup EulerBarotropicEquations
     */
    template <int dim, typename Number, typename MemorySpace>
    class HyperbolicSystemView
    {
    public:
      static_assert(
          std::is_same_v<MemorySpace, dealii::MemorySpace::Host> ||
              std::is_same_v<MemorySpace, dealii::MemorySpace::Default>,
          "Unexpected memory space");

      /**
       * @name Typedefs and constexpr constants
       */
      //@{

      /**
       * The underlying scalar number type.
       */
      using ScalarNumber = typename get_value_type<Number>::type;

      /**
       * The dimension of the state space.
       */
      static constexpr unsigned int problem_dimension = 1 + dim;

      /**
       * Storage type for a (conserved) state vector \f$\boldsymbol U\f$.
       */
      using state_type = dealii::Tensor<1, problem_dimension, Number>;

      /**
       * Storage type for the flux \f$\mathbf{f}\f$.
       */
      using flux_type =
          dealii::Tensor<1, problem_dimension, dealii::Tensor<1, dim, Number>>;

      /**
       * The storage type used for flux contributions.
       */
      using flux_contribution_type = flux_type;

      /**
       * The number of precomputed values.
       */
      static constexpr unsigned int n_precomputed_values = 3;

      /**
       * Array type used for precomputed values.
       */
      using precomputed_type = std::array<Number, n_precomputed_values>;

      /**
       * The number of precomputed initial values.
       */
      static constexpr unsigned int n_initial_precomputed_values = 0;

      /**
       * Array type used for precomputed initial values.
       */
      using initial_precomputed_type =
          std::array<Number, n_initial_precomputed_values>;

      template <int n_comp>
      using VectorView =
          MultiComponentVectorView<ScalarNumber, n_comp, MemorySpace, false>;

      /**
       * MulticomponentVectorView for accessing a vector of precomputed
       * states:
       */
      using PrecomputedVectorView = VectorView<n_precomputed_values>;

      /**
       * MulticomponentVectorView for accessing a vector of precomputed
       * initial states:
       */
      using InitialPrecomputedVectorView =
          VectorView<n_initial_precomputed_values>;

      //@}
      /**
       * @name Constructor and setup
       */
      //@{

      /**
       * Constructor taking a reference to the underlying
       * HyperbolicSystem
       */
      HyperbolicSystemView(const HyperbolicSystem &hyperbolic_system)
          : parameters_(
                hyperbolic_system.parameters_.template view<MemorySpace>())
          , barotropic_equation_of_state_(
                hyperbolic_system.selected_barotropic_equation_of_state_)
      {
      }

      //@}
      /**
       * @name Access to runtime parameters
       */
      //@{

      /**
       * Return the name of the selected barotropic equation of state.
       *
       * @note This function is only available on the host.
       */
      DEAL_II_ALWAYS_INLINE inline const std::string &
      barotropic_equation_of_state() const
      {
        return barotropic_equation_of_state_->name();
      }

      DEAL_II_HOST_DEVICE_ALWAYS_INLINE ScalarNumber reference_density() const
      {
        return ScalarNumber(parameters_->reference_density);
      }

      DEAL_II_HOST_DEVICE_ALWAYS_INLINE ScalarNumber
      vacuum_state_relaxation_small() const
      {
        return ScalarNumber(parameters_->vacuum_state_relaxation_small);
      }

      DEAL_II_HOST_DEVICE_ALWAYS_INLINE ScalarNumber
      vacuum_state_relaxation_large() const
      {
        return ScalarNumber(parameters_->vacuum_state_relaxation_large);
      }

      //@}
      /**
       * @name Low-level access to the selected equation of state
       *
       * @note The oracle functions beos_specific_internal_energy(),
       * beos_pressure(), and beos_speed_of_sound() call into the selected
       * barotropic equation of state and are thus only available on the
       * host.
       */
      //@{

      /**
       * For a given density \f$\rho\f$ return the
       * <i>specific</i> internal energy \f$e\f$.
       */
      DEAL_II_ALWAYS_INLINE inline Number
      beos_specific_internal_energy(const Number &rho) const
      {
        const auto &beos = barotropic_equation_of_state_;

        if constexpr (std::is_same_v<ScalarNumber, Number>) {
          return ScalarNumber(beos->specific_internal_energy(rho));
        } else {
          Number e;
          for (unsigned int k = 0; k < Number::size(); ++k) {
            e[k] = ScalarNumber(beos->specific_internal_energy(rho[k]));
          }
          return e;
        }
      }

      /**
       * For a given density \f$\rho\f$ return the pressure \f$p\f$.
       */
      DEAL_II_ALWAYS_INLINE inline Number beos_pressure(const Number &rho) const
      {
        const auto &beos = barotropic_equation_of_state_;

        if constexpr (std::is_same_v<ScalarNumber, Number>) {
          return ScalarNumber(beos->pressure(rho));
        } else {
          Number p;
          for (unsigned int k = 0; k < Number::size(); ++k) {
            p[k] = ScalarNumber(beos->pressure(rho[k]));
          }
          return p;
        }
      }

      /**
       * For a given density \f$\rho\f$ and <i>specific</i> internal
       * energy \f$e\f$ return the sound speed \f$a\f$.
       */
      DEAL_II_ALWAYS_INLINE inline Number
      beos_speed_of_sound(const Number &rho) const
      {
        const auto &beos = barotropic_equation_of_state_;

        if constexpr (std::is_same_v<ScalarNumber, Number>) {
          return ScalarNumber(beos->speed_of_sound(rho));
        } else {
          Number a;
          for (unsigned int k = 0; k < Number::size(); ++k) {
            a[k] = ScalarNumber(beos->speed_of_sound(rho[k]));
          }
          return a;
        }
      }

      /**
       * For a given density \f$\rho\f$ return the <i>specific</i>
       * internal energy \f$e\f$, the pressure \f$p\f$, and the sound
       * speed \f$a\f$, see
       * BarotropicEquationOfState::thermodynamic_quantities().
       */
      std::array<Number, 3> beos_evaluate(const Number &rho) const
      {
        const auto &beos = barotropic_equation_of_state_;

        if constexpr (std::is_same_v<ScalarNumber, Number>) {
          const auto [e, p, a] = beos->thermodynamic_quantities(rho);
          return {ScalarNumber(e), ScalarNumber(p), ScalarNumber(a)};
        } else {
          std::array<Number, 3> result;
          for (unsigned int k = 0; k < Number::size(); ++k) {
            const auto values = beos->thermodynamic_quantities(rho[k]);
            for (unsigned int c = 0; c < 3; ++c)
              result[c][k] = ScalarNumber(values[c]);
          }
          return result;
        }
      }

      //@}
      /**
       * @name Computing derived physical quantities
       */
      //@{

      /**
       * For a given (1+dim dimensional) state vector <code>U</code>, return
       * the density <code>U[0]</code>
       */
      static DEAL_II_HOST_DEVICE Number density(const state_type &U);

      /**
       * Given a density @p rho this function returns 0 if the magnitude
       * of rho is smaller or equal than relaxation_large * rho_cutoff.
       * Otherwise rho is returned unmodified. Here, rho_cutoff is the
       * reference density multiplied by eps.
       */
      DEAL_II_HOST_DEVICE Number filter_vacuum_density(const Number &rho) const;

      /**
       * For a given (1+dim dimensional) state vector <code>U</code>, return
       * the momentum vector <code>[U[1], ..., U[1+dim]]</code>.
       */
      static DEAL_II_HOST_DEVICE dealii::Tensor<1, dim, Number>
      momentum(const state_type &U);

      /**
       * For a given (1+dim dimensional) barotropic state vector
       * <code>U</code> and its specific internal energy \f$e(\rho)\f$,
       * compute and return the entropy (the total energy)
       * \f[
       *   \eta = \rho e(\rho) + \frac12\rho^{-1}|\vec m|^2.
       * \f]
       */
      DEAL_II_HOST_DEVICE Number mathematical_entropy(
          const state_type &U, const Number &specific_internal_energy) const;

      /**
       * For a given (1+dim dimensional) barotropic state vector
       * <code>U</code>, compute and return the derivative \f$\eta'\f$ of
       * the entropy.
       */
      DEAL_II_HOST_DEVICE state_type
      mathematical_entropy_derivative(const state_type &U,
                                      const Number &specific_internal_energy,
                                      const Number &pressure) const;

      /**
       * Returns whether the state @p U is admissible. If @p U is a
       * vectorized state then @p U is admissible if all vectorized values
       * are admissible.
       */
      DEAL_II_HOST_DEVICE bool is_admissible(const state_type &U) const;

      //@}
      /**
       * @name Special functions for boundary states
       */
      //@{

      /**
       * Decomposes a given state @p U into Riemann invariants and then
       * replaces the first or second Riemann characteristic from the one
       * taken from @p U_bar state. Note that the @p U_bar state is just the
       * prescribed dirichlet values.
       *
       * The Riemann invariants are \f$v\cdot n \mp \ell(\rho)\f$ with
       * \f$\ell(\rho) = \int_1^\rho a(s)/s\,ds\f$, evaluated with a
       * quadrature rule for the sound speed of the selected equation of
       * state, see riemann_characteristic().
       *
       * @note This function is only available on the host.
       */
      template <int component>
      state_type prescribe_riemann_characteristic(
          const state_type &U,
          const Number &p,
          const state_type &U_bar,
          const Number &p_bar,
          const dealii::Tensor<1, dim, Number> &normal) const;

      /**
       * Variant of prescribe_riemann_characteristic() for a given sound
       * speed @p speed_of_sound (a callable taking and returning a
       * double).
       *
       * @note This function is only available on the host.
       */
      template <int component, typename SoundSpeed>
      state_type
      riemann_characteristic(const state_type &U,
                             const state_type &U_bar,
                             const dealii::Tensor<1, dim, Number> &normal,
                             const SoundSpeed &speed_of_sound) const;

      /**
       * Apply the dynamic boundary conditions of
       * apply_boundary_conditions() for a given sound speed @p
       * speed_of_sound (a callable taking and returning a double).
       *
       * @note This function is only available on the host.
       */
      template <typename Lambda, typename SoundSpeed>
      state_type
      dynamic_boundary_conditions(const state_type &U,
                                  const dealii::Tensor<1, dim, Number> &normal,
                                  const Lambda &get_dirichlet_data,
                                  const SoundSpeed &speed_of_sound) const;

      /**
       * Apply boundary conditions.
       *
       * For the compressible Euler equations we have:
       *
       *  - Dirichlet boundary conditions by prescribing the return value of
       *    get_dirichlet_data() as is.
       *
       *  - Slip boundary conditions where we remove the normal component of
       *    the momentum.
       *
       *  - No slip boundary conditions where we set the momentum to 0.
       *
       *  - "Dynamic boundary" conditions that prescribe different Riemann
       *    invariants from the return value of get_dirichlet_data()
       *    depending on the flow state (supersonic versus subsonic, outflow
       *    versus inflow).
       *
       * @note Dynamic boundary conditions call into the selected equation of
       * state and are thus only available for views on the host memory
       * space.
       */
      template <typename Lambda>
      DEAL_II_HOST_DEVICE_ALWAYS_INLINE state_type
      apply_boundary_conditions(const dealii::types::boundary_id id,
                                const state_type &U,
                                const dealii::Tensor<1, dim, Number> &normal,
                                const Lambda &get_dirichlet_data) const;

      //@}
      /**
       * @name Flux computations
       */
      //@{

      /**
       * Given a state @p U and a pressure @p p compute the flux
       * \f[
       * \begin{pmatrix}
       *   \textbf m \\
       *   \textbf v\otimes \textbf m + p\mathbb{I}_d
       * \end{pmatrix},
       * \f]
       */
      DEAL_II_HOST_DEVICE flux_type f(const state_type &U,
                                      const Number &p) const;

      /**
       * Given a state @p U_i and an index @p i compute flux contributions.
       *
       * Intended usage:
       * ```
       * IndicatorView<dim, Number> indicator_view;
       * for (unsigned int i = n_internal; i < n_owned; ++i) {
       *   // ...
       *   const auto flux_i = flux_contribution(precomputed..., i, U_i);
       *   for (unsigned int col_idx = 1; col_idx < row_length; ++col_idx) {
       *     // ...
       *     const auto flux_j = flux_contribution(precomputed..., js, U_j);
       *     const auto flux_ij = flux_divergence(flux_i, flux_j, c_ij);
       *   }
       * }
       * ```
       *
       * For the Euler equations we simply compute <code>f(U_i)</code>.
       */
      DEAL_II_HOST_DEVICE
      flux_contribution_type
      flux_contribution(const PrecomputedVectorView &pv,
                        const InitialPrecomputedVectorView &piv,
                        const unsigned int i,
                        const state_type &U_i) const;

      DEAL_II_HOST_DEVICE
      flux_contribution_type
      flux_contribution(const PrecomputedVectorView &pv,
                        const InitialPrecomputedVectorView &piv,
                        const unsigned int *js,
                        const state_type &U_j) const;

      /**
       * Given flux contributions @p flux_i and @p flux_j compute the flux
       * <code>(-f(U_i) - f(U_j)</code>
       */
      DEAL_II_HOST_DEVICE
      state_type
      flux_divergence(const flux_contribution_type &flux_i,
                      const flux_contribution_type &flux_j,
                      const dealii::Tensor<1, dim, Number> &c_ij) const;

      /**
       * The low-order and high-order fluxes are the same:
       */
      static constexpr bool have_high_order_flux = false;

      /** The full flux is integrated explicitly: */
      static constexpr bool have_implicit_flux = false;

      DEAL_II_HOST_DEVICE
      state_type high_order_flux_divergence(
          const flux_contribution_type &flux_i,
          const flux_contribution_type &flux_j,
          const dealii::Tensor<1, dim, Number> &c_ij) const = delete;

      //@}
      /**
       * @name Computing stencil source terms
       */
      //@{

      /** We do not have source terms */
      static constexpr bool have_source_terms = false;

      DEAL_II_HOST_DEVICE
      state_type nodal_source(const PrecomputedVectorView &pv,
                              const InitialPrecomputedVectorView &ipv,
                              const unsigned int i,
                              const state_type &U_i,
                              const ScalarNumber tau) const = delete;

      DEAL_II_HOST_DEVICE
      state_type nodal_source(const PrecomputedVectorView &pv,
                              const InitialPrecomputedVectorView &ipv,
                              const unsigned int *js,
                              const state_type &U_j,
                              const ScalarNumber tau) const = delete;

      //@}
      /**
       * @name State transformations
       */
      //@{

      /**
       * Given a state vector associated with a different spatial
       * dimensions than the current one, return an "expanded" version of
       * the state vector associated with @a dim spatial dimensions where
       * the momentum vector of the conserved state @p state is expaned
       * with zeros to a total length of @a dim entries.
       *
       * @note @a dim has to be larger or equal than the dimension of the
       * @a ST vector.
       */
      template <typename ST>
      DEAL_II_HOST_DEVICE state_type expand_state(const ST &state) const;

      /**
       * Given an initial state [rho, u_1, ..., u_d, p] return a
       * conserved state [rho, m_1, ..., m_d, E]. Most notably, the
       * specific equation of state oracle is queried to convert the
       * pressure value into a specific internal energy.
       *
       * @note This function is used to conveniently convert (user
       * provided) primitive initial states with pressure values to a
       * conserved state in the initial states of the Euler equations. As
       * such, this function is implemented in the Euler::HyperbolicSystem
       * and EulerBarotropic::HyperbolicSystem classes.
       */
      template <typename ST>
      DEAL_II_HOST_DEVICE state_type
      from_initial_state(const ST &initial_state) const;

      /**
       * Given a primitive state [rho, v_1, ..., v_d] return a conserved
       * state.
       */
      DEAL_II_HOST_DEVICE
      state_type from_primitive_state(const state_type &primitive_state) const;

      /**
       * Given a conserved state return a primitive state [rho, v_1, ..., v_d]
       */
      DEAL_II_HOST_DEVICE
      state_type to_primitive_state(const state_type &state) const;

      /**
       * Transform the current state according to a given operator
       * @p lambda acting on a @a dim dimensional momentum (or velocity)
       * vector.
       */
      template <typename Lambda>
      DEAL_II_HOST_DEVICE state_type apply_galilei_transform(
          const state_type &state, const Lambda &lambda) const;

    private:
      //@}
      /**
       * @name Internal data
       */
      //@{

      const HyperbolicSystem::Parameters *const parameters_;

      /* Only valid (and dereferenced) on the host: */
      const BarotropicEquationOfState *const barotropic_equation_of_state_;

      //@}
    }; /* HyperbolicSystemView */


    /*
     * -------------------------------------------------------------------------
     * Inline definitions
     * -------------------------------------------------------------------------
     */


    inline HyperbolicSystem::HyperbolicSystem(const std::string &subsection)
        : Interface::HyperbolicSystem(
              "Compressible Euler equations "
              "(barotropic EOS, optimized barotropic)",
              {{{"rho", "m"},
                {"rho", "m_1", "m_2"},
                {"rho", "m_1", "m_2", "m_3"}}},
              {{{"rho", "v"},
                {"rho", "v_1", "v_2"},
                {"rho", "v_1", "v_2", "v_3"}}},
              {{{"e", "p", "a"}, {"e", "p", "a"}, {"e", "p", "a"}}},
              {},
              subsection)
        , parameters_("euler_barotropic_hyperbolic_system_parameters",
                      TransferPolicy::implicit_transfers_host_resident)
    {
      /* reference remains valid due to implicit_transfers_host_resident */
      auto &parameters = *parameters_.view();

      barotropic_equation_of_state_list_ =
          BarotropicEquationOfStateLibrary::create(subsection);

      barotropic_equation_of_state_ = "isothermal";
      add_parameter("barotropic equation of state",
                    barotropic_equation_of_state_,
                    "The barotropic equation of state. Valid names are given "
                    "by any of the subsections defined below",
                    this->prm,
                    BarotropicEquationOfStateLibrary::selection(
                        barotropic_equation_of_state_list_));

      parameters.reference_density = 1.;
      add_parameter("reference density",
                    parameters.reference_density,
                    "Problem specific density reference");

      parameters.vacuum_state_relaxation_small = 1.e2;
      add_parameter("vacuum state relaxation small",
                    parameters.vacuum_state_relaxation_small,
                    "Problem specific vacuum relaxation parameter");

      parameters.vacuum_state_relaxation_large = 1.e4;
      add_parameter("vacuum state relaxation large",
                    parameters.vacuum_state_relaxation_large,
                    "Problem specific vacuum relaxation parameter");

      ParameterAcceptor::parse_parameters_call_back.connect(
          [this] { update_parameters(); });

      update_parameters();
    }


    inline void HyperbolicSystem::update_parameters()
    {
      selected_barotropic_equation_of_state_ =
          &BarotropicEquationOfStateLibrary::select(
              barotropic_equation_of_state_list_,
              barotropic_equation_of_state_);
      problem_name_ = "Compressible Euler equations (" +
                      selected_barotropic_equation_of_state_->name() +
                      " EOS, optimized barotropic)";

      /* invalidates view on default memory space */
      parameters_.view();
    }


    template <typename MemorySpace, int dim, typename ScalarNumber>
    inline void HyperbolicSystem::fill_precomputed_values(
        const Interface::OfflineData<dim, ScalarNumber> &offline_data,
        StateVector<ScalarNumber> &state_vector,
        const bool skip_constrained_dofs) const
    {
      using HostSpace = dealii::MemorySpace::Host;

      const unsigned int n_internal = offline_data.n_locally_internal();
      const unsigned int n_owned = offline_data.n_locally_owned();

      using ScalarView = HyperbolicSystemView<dim, ScalarNumber>;

      auto &U = state_vector.state;
      auto &precomputed = state_vector.precomputed;

      /*
       * Compute the specific internal energy, pressure, and speed of sound.
       * This requires calling into the selected equation of state, which
       * is only possible on the host memory space. Thus, temporarily
       * transfer the state vector and the precomputed values to the host
       * memory space:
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

      {
        const auto sparsity_simd_view =
            offline_data.sparsity_pattern().template view<HostSpace>();

        /* We only read the hyperbolic state vector: */
        const auto U_view =
            std::as_const(U)
                .template view<ScalarView::problem_dimension, HostSpace>();
        const auto precomputed_view =
            precomputed
                .template view<ScalarView::n_precomputed_values, HostSpace>();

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

          /* A single call into the selected equation of state: */
          const auto [e_i, p_i, a_i] = view.beos_evaluate(rho_i);

          const precomputed_type prec_i{e_i, p_i, a_i};
          precomputed_view.template write_tensor<T>(prec_i, i);
        };

        loop<HostSpace, ScalarNumber>(
            "hyperbolic_kernel_01b", body, 0, n_internal, n_owned);
      }

      if constexpr (transfer) {
        /* Drop the (now stale) host mirror unless it was resident before: */
        if (!host_resident)
          U.template move_to_memory_space<MemorySpace>();
        precomputed.template move_to_memory_space<MemorySpace>();
      }
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE Number
    HyperbolicSystemView<dim, Number, MemorySpace>::density(const state_type &U)
    {
      return U[0];
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE Number
    HyperbolicSystemView<dim, Number, MemorySpace>::filter_vacuum_density(
        const Number &rho) const
    {
      constexpr ScalarNumber eps = std::numeric_limits<ScalarNumber>::epsilon();
      const Number rho_cutoff_large =
          reference_density() * vacuum_state_relaxation_large() * eps;

      return ryujin::compare_and_apply_mask<dealii::SIMDComparison::less_than>(
          std::abs(rho), rho_cutoff_large, Number(0.), rho);
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE dealii::Tensor<1, dim, Number>
    HyperbolicSystemView<dim, Number, MemorySpace>::momentum(
        const state_type &U)
    {
      dealii::Tensor<1, dim, Number> result;
      for (unsigned int i = 0; i < dim; ++i)
        result[i] = U[1 + i];
      return result;
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE Number
    HyperbolicSystemView<dim, Number, MemorySpace>::mathematical_entropy(
        const state_type &U, const Number &specific_internal_energy) const
    {
      const auto rho = density(U);
      const auto rho_inverse = ScalarNumber(1.) / rho;
      const auto m = momentum(U);

      return rho * specific_internal_energy +
             ScalarNumber(0.5) * rho_inverse * m.norm_square();
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::
        mathematical_entropy_derivative(const state_type &U,
                                        const Number &specific_internal_energy,
                                        const Number &pressure) const
        -> state_type
    {
      const auto rho = density(U);
      const auto rho_inverse = ScalarNumber(1.) / rho;
      const auto m = momentum(U);

      state_type result;

      result[0] =
          specific_internal_energy + rho_inverse * pressure -
          ScalarNumber(0.5) * rho_inverse * rho_inverse * m.norm_square();
      for (unsigned int i = 0; i < dim; ++i)
        result[1 + i] = rho_inverse * m[i];

      return result;
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE bool
    HyperbolicSystemView<dim, Number, MemorySpace>::is_admissible(
        const state_type &U) const
    {
      const auto rho = density(U);
      constexpr auto gt = dealii::SIMDComparison::greater_than;
      using T = Number;
      const auto test =
          ryujin::compare_and_apply_mask<gt>(rho, T(0.), T(0.), T(-1.));

#ifdef DEBUG_OUTPUT
      if (!(test == Number(0.))) {
        std::cout << std::fixed << std::setprecision(16);
        std::cout << "Bounds violation: Negative state [rho, e] detected!\n";
        std::cout << "\t\trho:           " << rho << "\n";
      }
#endif

      return (test == Number(0.));
    }


    template <int dim, typename Number, typename MemorySpace>
    template <int component>
    DEAL_II_ALWAYS_INLINE inline auto
    HyperbolicSystemView<dim, Number, MemorySpace>::
        prescribe_riemann_characteristic(
            const state_type &U,
            const Number & /*p*/,
            const state_type &U_bar,
            const Number & /*p_bar*/,
            const dealii::Tensor<1, dim, Number> &normal) const -> state_type
    {
      const auto a = [&](const double rho) {
        return double(beos_speed_of_sound(Number(rho)));
      };
      return riemann_characteristic<component>(U, U_bar, normal, a);
    }


    template <int dim, typename Number, typename MemorySpace>
    template <int component, typename SoundSpeed>
    DEAL_II_ALWAYS_INLINE inline auto
    HyperbolicSystemView<dim, Number, MemorySpace>::riemann_characteristic(
        const state_type &U,
        const state_type &U_bar,
        const dealii::Tensor<1, dim, Number> &normal,
        const SoundSpeed &a) const -> state_type
    {
      static_assert(component == 1 || component == 2,
                    "component has to be 1 or 2");

      if constexpr (!std::is_same_v<ScalarNumber, Number>) {
        AssertThrow(false, dealii::ExcNotImplemented());
        __builtin_trap();
        return state_type{};
      } else {
        /*
         * The Riemann invariants of the barotropic Euler equations are
         * v·n -/+ l(rho) with l(rho) = int^rho a(s)/s ds. Only
         * differences of l enter, so we integrate from the prescribed
         * density rho_bar,
         *   l(rho) = int_{log rho_bar}^{log rho} a(e^x) dx,
         * with a composite three point Gauss rule:
         */
        const double x_bar = std::log(double(density(U_bar)));

        const auto l = [&](const double rho) {
          constexpr int n_intervals = 4;
          constexpr double x_q[3] = {-0.774596669241483377,
                                     0., //
                                     0.774596669241483377};
          constexpr double w_q[3] = {5. / 9., 8. / 9., 5. / 9.};
          const double h = (std::log(rho) - x_bar) / n_intervals;
          double result = 0.;
          for (int k = 0; k < n_intervals; ++k)
            for (int q = 0; q < 3; ++q)
              result += 0.5 * h * w_q[q] *
                        a(std::exp(x_bar + (k + 0.5 + 0.5 * x_q[q]) * h));
          return result;
        };

        const auto rho = density(U);
        const auto rho_bar = density(U_bar);
        const auto vn = momentum(U) * normal / rho;
        const auto vn_bar = momentum(U_bar) * normal / rho_bar;

        /* First Riemann characteristic v·n - l(rho): */
        const double R_1 = component == 1 ? vn_bar - l(rho_bar) : vn - l(rho);

        /* Second Riemann characteristic v·n + l(rho): */
        const double R_2 = component == 2 ? vn_bar + l(rho_bar) : vn + l(rho);

        const auto vperp = momentum(U) / rho - vn * normal;
        const auto vn_new = Number(0.5 * (R_1 + R_2));

        /* Solve l(rho_new) = (R_2 - R_1)/2 with Newton's method in log(rho): */
        const double target = 0.5 * (R_2 - R_1);
        double x = std::log(double(rho));
        for (unsigned int k = 0; k < 50; ++k) {
          const double rho_k = std::exp(x);
          auto dx = -(l(rho_k) - target) / a(rho_k);
          dx = std::max(-2., std::min(2., dx));
          x = std::max(-60., std::min(60., x + dx));
          if (std::abs(dx) < 1.e-13)
            break;
        }
        const auto rho_new = Number(std::exp(x));

        state_type U_new;
        U_new[0] = rho_new;
        for (unsigned int d = 0; d < dim; ++d)
          U_new[1 + d] = rho_new * (vn_new * normal + vperp)[d];
        return U_new;
      }
    }


    template <int dim, typename Number, typename MemorySpace>
    template <typename Lambda>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::apply_boundary_conditions(
        dealii::types::boundary_id id,
        const state_type &U,
        const dealii::Tensor<1, dim, Number> &normal,
        const Lambda &get_dirichlet_data) const -> state_type
    {
      state_type result = U;

      if (id == Boundary::dirichlet) {
        result = get_dirichlet_data();

      } else if (id == Boundary::dirichlet_momentum) {
        /* Only enforce Dirichlet conditions on the momentum: */
        auto m_dirichlet = momentum(get_dirichlet_data());
        for (unsigned int k = 0; k < dim; ++k)
          result[k + 1] = m_dirichlet[k];

      } else if (id == Boundary::dirichlet_velocity) {
        /* Only enforce Dirichlet conditions on the velocity: */
        const auto U_dirichlet = get_dirichlet_data();
        const auto rho_dirichlet = density(U_dirichlet);
        const auto v_dirichlet = momentum(U_dirichlet) / rho_dirichlet;
        const auto rho = density(result);
        for (unsigned int k = 0; k < dim; ++k)
          result[k + 1] = rho * v_dirichlet[k];

      } else if (id == Boundary::slip) {
        auto m = momentum(U);
        m -= 1. * (m * normal) * normal;
        for (unsigned int k = 0; k < dim; ++k)
          result[k + 1] = m[k];

      } else if (id == Boundary::no_slip) {
        for (unsigned int k = 0; k < dim; ++k)
          result[k + 1] = Number(0.);

      } else if (id == Boundary::dynamic) {
        if constexpr (std::is_same_v<MemorySpace, dealii::MemorySpace::Host>) {
          const auto a = [&](const double rho) {
            return double(beos_speed_of_sound(Number(rho)));
          };
          result =
              dynamic_boundary_conditions(U, normal, get_dirichlet_data, a);
        } else {
          Assert(false, dealii::ExcNotImplemented());
        }

      } else {
        Assert(false, dealii::ExcNotImplemented());
      }

      return result;
    }


    template <int dim, typename Number, typename MemorySpace>
    template <typename Lambda, typename SoundSpeed>
    DEAL_II_ALWAYS_INLINE inline auto
    HyperbolicSystemView<dim, Number, MemorySpace>::dynamic_boundary_conditions(
        const state_type &U,
        const dealii::Tensor<1, dim, Number> &normal,
        const Lambda &get_dirichlet_data,
        const SoundSpeed &speed_of_sound) const -> state_type
    {
      /*
       * On dynamic boundary conditions, we distinguish four cases:
       *
       *  - supersonic inflow: prescribe full state
       *  - subsonic inflow:
       *      decompose into Riemann invariants and leave R_2
       *      characteristic untouched.
       *  - supersonic outflow: do nothing
       *  - subsonic outflow:
       *      decompose into Riemann invariants and prescribe incoming
       *      R_1 characteristic.
       */
      const auto rho = density(U);
      const auto a = Number(speed_of_sound(double(rho)));
      const auto vn = momentum(U) * normal / rho;

      /* Supersonic inflow: */
      if (vn < -a)
        return get_dirichlet_data();

      /* Subsonic inflow: */
      if (vn <= 0.)
        return riemann_characteristic<2>(
            get_dirichlet_data(), U, normal, speed_of_sound);

      /* Subsonic outflow: */
      if (vn <= a)
        return riemann_characteristic<1>(
            U, get_dirichlet_data(), normal, speed_of_sound);

      /* Supersonic outflow: do nothing, i.e., keep U as is */
      return U;
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::f(const state_type &U,
                                                      const Number &p) const
        -> flux_type
    {
      const auto rho_inverse = ScalarNumber(1.) / density(U);
      const auto m = momentum(U);

      flux_type result;

      result[0] = m;
      for (unsigned int i = 0; i < dim; ++i) {
        result[1 + i] = m * (m[i] * rho_inverse);
        result[1 + i][i] += p;
      }

      return result;
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::flux_contribution(
        const PrecomputedVectorView &pv,
        const InitialPrecomputedVectorView & /*piv*/,
        const unsigned int i,
        const state_type &U_i) const -> flux_contribution_type
    {
      const auto &[e_i, p_i, a_i] =
          pv.template read_tensor<Number, precomputed_type>(i);
      return f(U_i, p_i);
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::flux_contribution(
        const PrecomputedVectorView &pv,
        const InitialPrecomputedVectorView & /*piv*/,
        const unsigned int *js,
        const state_type &U_j) const -> flux_contribution_type
    {
      const auto &[e_j, p_j, a_j] =
          pv.template read_tensor<Number, precomputed_type>(js);
      return f(U_j, p_j);
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::flux_divergence(
        const flux_contribution_type &flux_i,
        const flux_contribution_type &flux_j,
        const dealii::Tensor<1, dim, Number> &c_ij) const -> state_type
    {
      return -contract(add(flux_i, flux_j), c_ij);
    }


    template <int dim, typename Number, typename MemorySpace>
    template <typename ST>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::expand_state(
        const ST &state) const -> state_type
    {
      using T = typename ST::value_type;
      static_assert(std::is_same_v<Number, T>, "template mismatch");

      constexpr auto dim2 = ST::dimension - 1;
      static_assert(dim >= dim2,
                    "the space dimension of the argument state must not be "
                    "larger than the one of the target state");

      state_type result;
      result[0] = state[0];
      for (unsigned int i = 1; i < dim2 + 1; ++i)
        result[i] = state[i];

      return result;
    }


    template <int dim, typename Number, typename MemorySpace>
    template <typename ST>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::from_initial_state(
        const ST &initial_state) const -> state_type
    {
      const auto primitive_state = expand_state(initial_state);
      return from_primitive_state(primitive_state);
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::from_primitive_state(
        const state_type &primitive_state) const -> state_type
    {
      const auto rho = density(primitive_state);

      auto state = primitive_state;
      /* Fix up momentum: */
      for (unsigned int i = 1; i < dim + 1; ++i)
        state[i] *= rho;

      return state;
    }


    template <int dim, typename Number, typename MemorySpace>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::to_primitive_state(
        const state_type &state) const -> state_type
    {
      const auto rho = density(state);
      const auto rho_inverse = Number(1.) / rho;

      auto primitive_state = state;
      /* Fix up velocity: */
      for (unsigned int i = 1; i < dim + 1; ++i)
        primitive_state[i] *= rho_inverse;

      return primitive_state;
    }


    template <int dim, typename Number, typename MemorySpace>
    template <typename Lambda>
    DEAL_II_HOST_DEVICE_ALWAYS_INLINE auto
    HyperbolicSystemView<dim, Number, MemorySpace>::apply_galilei_transform(
        const state_type &state, const Lambda &lambda) const -> state_type
    {
      auto result = state;
      const auto M = lambda(momentum(state));
      for (unsigned int d = 0; d < dim; ++d)
        result[1 + d] = M[d];
      return result;
    }
  } // namespace EulerBarotropic
} // namespace ryujin
