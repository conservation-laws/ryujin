//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2025 - 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/base/mpi_ensemble.h>
#include <ryujin/base/observer_pointer.h>
#include <ryujin/discretization/offline_data.h>
#include <ryujin/euler_barotropic_all_mach/elliptic_operator.h>
#include <ryujin/euler_barotropic_all_mach/hyperbolic_description.h>
#include <ryujin/euler_barotropic_all_mach/parabolic_system.h>
#include <ryujin/interface/parabolic_module.h>
#include <ryujin/typed/initial_values.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

#include <vector>

namespace ryujin
{
  namespace EulerBarotropicAllMach
  {
    /**
     * The implicit correction step of the all-Mach IMEX splitting of the
     * barotropic Euler equations: given the hyperbolic prediction, solve
     * an elliptic problem for the potential \f$\phi\f$ in the continuous
     * \f$Q_1\f$ space and correct momentum and density, see
     * @cite ryujin-2026-9, Definition 4.1 and Algorithm 4.1.
     *
     * The step is linearized around the old state \f$U^n\f$, which has to
     * be supplied as the first stage vector of backward_euler_step().
     *
     * @ingroup EulerBarotropicAllMachEquations
     */
    template <int dim, typename Number = double>
    class ParabolicModule final : public Interface::ParabolicModule<dim, Number>
    {
    public:
      /**
       * @name Typedefs and constexpr constants
       */
      //@{

      using StageVectors =
          typename Interface::ParabolicModule<dim, Number>::StageVectors;

      using StageWeights =
          typename Interface::ParabolicModule<dim, Number>::StageWeights;

      using HyperbolicDescription =
          EulerBarotropicAllMach::HyperbolicDescription;

      using HyperbolicSystem = EulerBarotropicAllMach::HyperbolicSystem;

      using InitialValues =
          typename HyperbolicDescription::template InitialValues<dim, Number>;

      using View = typename HyperbolicSystem::template View<dim, Number>;

      using ParabolicSystem = EulerBarotropicAllMach::ParabolicSystem;

      using ScalarNumber = typename View::ScalarNumber;

      static constexpr auto problem_dimension = View::problem_dimension;

      static constexpr auto n_precomputed_values = View::n_precomputed_values;

      using state_type = typename View::state_type;

      using BlockHostVector =
          dealii::LinearAlgebra::distributed::BlockVector<Number>;

      /**
       * The number of dynamic state vectors: the potential phi.
       */
      static constexpr unsigned int n_dynamic_state_vectors = 1;

      //@}
      /**
       * @name Constructor and setup
       */
      //@{

      /**
       * Constructor.
       */
      ParabolicModule(const MPIEnsemble &mpi_ensemble,
                      const OfflineData<dim, dim, Number> &offline_data,
                      const HyperbolicSystem &hyperbolic_system,
                      const ParabolicSystem &parabolic_system,
                      const InitialValues &initial_values,
                      const std::string &subsection = "ParabolicModule");

      /**
       * Prepare time stepping. A call to @p prepare() allocates temporary
       * storage and is necessary before any of the following time-stepping
       * functions can be called.
       */
      void prepare() override;

      //@}
      /**
       * @name Functions for performing implicit time steps
       */
      //@{

      /**
       * (Re)initialize the dynamic state vector component of the state
       * vector.
       */
      void
      reinit_state_vector(StateVector<Number> &state_vector) const override;

      /**
       * Nothing to do: the initial value of the potential is not needed.
       */
      void prepare_state_vector(StateVector<Number> & /*state_vector*/,
                                Number /*t*/) const override
      {
      }


      /**
       * Given a reference to a previous state vector @p old_state_vector
       * at time @p t and a time-step size @p tau perform an implicit
       * backward Euler step (and store the result in @p new_state_vector).
       *
       * The stage state vectors together with the two lists of weights
       * are used to construct the right-hand side of the stage, see
       * Interface::ParabolicModule::backward_euler_step(). The first stage
       * vector has to be the old state \f$U^n\f$.
       */
      Number backward_euler_step(
          const StateVector<Number> &old_state_vector,
          StageVectors stage_state_vectors,
          StageWeights stage_weights_explicit,
          StageWeights stage_weights_implicit,
          StateVector<Number> &new_state_vector,
          Number t,
          Number tau,
          Number tau_max = std::numeric_limits<Number>::max()) const override;

      /**
       * Perform the update of a stage without implicit solve, see
       * Interface::ParabolicModule::stage_combination_step(). The update
       * is the correction step of backward_euler_step() with a vanishing
       * weight of the new state: the elliptic problem reduces to a
       * projection of the stage potentials.
       */
      Number stage_combination_step(const StateVector<Number> &old_state_vector,
                                    StageVectors stage_state_vectors,
                                    StageWeights stage_weights_explicit,
                                    StageWeights stage_weights_implicit,
                                    StateVector<Number> &new_state_vector,
                                    Number t,
                                    Number tau) const override;

      //@}
      /**
       * @name Information and statistics
       */
      //@{

      /**
       * Print a status line with solver statistics. This function is used
       * for constructing the status message displayed periodically in the
       * Scheduler.
       */
      void print_solver_statistics(std::ostream &output) const override;

      //@}

    private:
      /**
       * @name Run time options
       */
      //@{

      bool use_gmg_;
      unsigned int gmg_max_iter_;
      double gmg_smoother_range_;
      double gmg_smoother_max_eig_;
      unsigned int gmg_smoother_degree_;
      unsigned int gmg_smoother_n_cg_iter_;
      unsigned int gmg_min_level_;

      Number tolerance_;
      bool tolerance_linfty_norm_;

      double graph_viscosity_scaling_;
      double graph_viscosity_threshold_;

      //@}
      /**
       * @name Internal data
       */
      //@{

      // FIXME: refactor
      static constexpr unsigned int order_fe = 1;
      static constexpr unsigned int order_fe_hyp = 1;
      static constexpr unsigned int order_quad = order_fe_hyp + 1;

      const MPIEnsemble &mpi_ensemble_;

      dealii::ObserverPointer<const HyperbolicSystem> hyperbolic_system_;
      dealii::ObserverPointer<const ryujin::OfflineData<dim, dim, Number>>
          offline_data_;
      dealii::ObserverPointer<const InitialValues> initial_values_;

      mutable unsigned int cycle_;
      mutable double n_iterations_step_;

      dealii::MatrixFree<dim, Number> matrix_free_;

      EllipticOperator<dim, Number> elliptic_operator_;
      MGSmoother<dim, Number> multigrid_preconditioner_;
      typename MGSmoother<dim, Number>::MultigridParameters
          multigrid_parameters_;

      dealii::AffineConstraints<Number> affine_constraints_potential_;

      mutable dealii::DiagonalMatrix<ScalarHostVector<Number>>
          diagonal_preconditioner_;

      /* Scalar vectors in the continuous space of the potential: */
      mutable ScalarHostVector<Number> delta_phi_;
      mutable ScalarHostVector<Number> potential_;
      mutable ScalarHostVector<Number> potential_rhs_;
      mutable ScalarHostVector<Number> rescaled_sound_speed_cg_;

      /* Scalar and block vectors in the hyperbolic ansatz space: */
      mutable ScalarHostVector<Number> temp_dg_;
      mutable ScalarHostVector<Number> rho_w_;
      mutable BlockHostVector delta_m_;
      mutable BlockHostVector mass_flux_;

      /*
       * True if nodal_product() is a diagonal scaling, i.e., for a cG
       * ansatz on a mesh without hanging nodes:
       */
      bool nodal_product_is_diagonal_;

      /*
       * Vectors of the graph viscosity substep, accessed with the column
       * indices of the hyperbolic sparsity pattern:
       */
      mutable ScalarHostVector<Number> acoustic_cfl_;
      mutable ScalarHostVector<Number> alpha_;
      mutable BlockHostVector mean_difference_;
      mutable BlockHostVector mean_abs_difference_;
      mutable BlockHostVector mean_difference_min_;
      mutable BlockHostVector mean_difference_max_;

      //@}
      /**
       * @name Internal methods
       */
      //@{

      /**
       * Create the affine constraints of the potential (hanging nodes and
       * periodic boundaries; natural boundary conditions otherwise).
       */
      void create_constraints();

      /**
       * Add \f$(f, z)_h\f$ for all basis functions \f$z\f$ of the
       * continuous space of the potential to @p dst, where @p src is a
       * scalar function \f$f\f$ of the hyperbolic ansatz space and
       * \f$(\cdot,\cdot)_h\f$ denotes the nodal quadrature. For a cG
       * ansatz on a mesh without hanging nodes this is the diagonal
       * scaling \f$m^M_k f_k\f$.
       */
      void nodal_product(ScalarHostVector<Number> &dst,
                         const ScalarHostVector<Number> &src) const;

      /**
       * Interpolate the scalar function @p src of the continuous space of
       * the potential into the hyperbolic ansatz space: @p dst holds the
       * values of @p src at the nodes of the hyperbolic ansatz space. This
       * is the transpose of nodal_product() without the quadrature
       * weights. Only used for a discontinuous ansatz; for a cG ansatz the
       * two spaces coincide.
       */
      void nodal_interpolation(ScalarHostVector<Number> &dst,
                               const ScalarHostVector<Number> &src) const;

      /**
       * Project the scalar function @p src of the hyperbolic ansatz space
       * onto the continuous space of the potential: nodal_product()
       * divided by the lumped mass matrix.
       */
      void nodal_projection(ScalarHostVector<Number> &dst,
                            const ScalarHostVector<Number> &src) const;

      /**
       * Multiply the vector @p dst of the continuous space of the
       * potential by @p factor and divide it by the lumped mass matrix.
       */
      void divide_by_lumped_mass(ScalarHostVector<Number> &dst,
                                 const Number factor) const;

      /**
       * Compute \f$(\boldsymbol m,\nabla z) - \langle\boldsymbol
       * m\cdot\boldsymbol n, z\rangle\f$ (exactly integrated) for all
       * test functions \f$z\f$ of the continuous space of the potential.
       */
      void weak_divergence(ScalarHostVector<Number> &dst,
                           const BlockHostVector &src,
                           const bool zero_dst) const;

      /**
       * Assemble the stage data of the right-hand side from the stage
       * state vectors and their implicit weights, see
       * backward_euler_step(). The first stage vector has to be the old
       * state \f$U^n\f$.
       */
      void assemble_stage_data(StageVectors stage_state_vectors,
                               StageWeights stage_weights_implicit) const;

      /**
       * Given the hyperbolic prediction @p old_state_vector, remove the
       * implicit flux of the stages that it contains with the explicit
       * weights @p stage_weights_explicit, solve the elliptic problem with
       * the stage data assembled in assemble_stage_data(), implicit weight
       * @p w_ll and time-step size @p tau, apply the optional graph
       * viscosity substep, and store the corrected state in @p
       * new_state_vector.
       */
      void step(const StateVector<Number> &old_state_vector,
                StageVectors stage_state_vectors,
                StageWeights stage_weights_explicit,
                StateVector<Number> &new_state_vector,
                Number t,
                Number w_ll,
                Number tau) const;

      //@}
    };
  } // namespace EulerBarotropicAllMach
} // namespace ryujin
