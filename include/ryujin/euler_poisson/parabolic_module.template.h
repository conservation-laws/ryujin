//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/computing_timer.h>
#include <ryujin/base/convenience_macros.h>
#include <ryujin/base/loop.h>
#include <ryujin/base/simd.h>
#include <ryujin/concept/euler_view.h>
#include <ryujin/euler_poisson/laplace_operator.h>
#include <ryujin/euler_poisson/parabolic_module.h>

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/linear_operator.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/vector_tools.templates.h>


namespace ryujin
{
  namespace EulerPoisson
  {
    using namespace dealii;

    template <typename HyperbolicDescription, int dim, typename Number>
    ParabolicModule<HyperbolicDescription, dim, Number>::ParabolicModule(
        const MPIEnsemble &mpi_ensemble,
        const OfflineData<dim, dim, Number> &offline_data,
        const HyperbolicSystem &hyperbolic_system,
        const ParabolicSystem &parabolic_system,
        const InitialValues &initial_values,
        const std::string &subsection)
        : Interface::ParabolicModule<dim, Number>(subsection)
        , mpi_ensemble_(mpi_ensemble)
        , hyperbolic_system_(&hyperbolic_system)
        , parabolic_system_(&parabolic_system)
        , offline_data_(&offline_data)
        , initial_values_(&initial_values)
        , cycle_(0)
        , n_iterations_gauss_(0)
        , n_iterations_step_(0)
        , potential_initialized_(false)
        , t_background_density_(std::numeric_limits<Number>::lowest())
        , t_magnetic_field_(std::numeric_limits<Number>::lowest())
    {
      tolerance_ = Number(1.0e-12);
      this->add_parameter(
          "tolerance", tolerance_, "Tolerance for linear solvers");

      tolerance_linfty_norm_ = false;
      this->add_parameter(
          "tolerance linfty norm",
          tolerance_linfty_norm_,
          "Use the l_infty norm instead of the l_2 norm for the "
          "stopping criterion");

      gauss_law_restart_strategy_ = GaussLawRestartStrategy::no_restart;
      this->add_parameter(
          "gauss law restart strategy",
          gauss_law_restart_strategy_,
          "Strategy used when restarting the gauss law. Options are "
          "\'no restart\', \'full restart\', \'correction\', "
          "\'static no restart\', and \'static full restart\'.");

      gmg_smoother_n_cg_iter_ = 10;
      this->add_parameter(
          "multigrid - chebyshev cg iter",
          gmg_smoother_n_cg_iter_,
          "Chebyshev smoother: number of CG iterations to approximate "
          "eigenvalue");

      gmg_smoother_degree_ = 3;
      this->add_parameter("multigrid - chebyshev degree",
                          gmg_smoother_degree_,
                          "Chebyshev smoother: degree");

      gmg_smoother_max_eig_ = 2.0;
      this->add_parameter("multigrid - chebyshev max eig",
                          gmg_smoother_max_eig_,
                          "Chebyshev smoother: maximal eigenvalue");

      gmg_smoother_range_ = 8.;
      this->add_parameter("multigrid - chebyshev range",
                          gmg_smoother_range_,
                          "Chebyshev smoother: eigenvalue range parameter");

      gmg_max_iter_ = 15;
      this->add_parameter("multigrid - max iter",
                          gmg_max_iter_,
                          "Maximal number of CG iterations with GMG smoother");

      gmg_min_level_ = 0;
      this->add_parameter(
          "multigrid - min level",
          gmg_min_level_,
          "Minimal mesh level to be visited in the geometric multigrid "
          "cycle where the coarse grid solver (Chebyshev) is called");

      electrostatic_configuration_list_ =
          ElectrostaticConfigurationLibrary<dim, Number>::create(
              parabolic_system_->subsection());

      const auto populate = [this]() {
        selected_electrostatic_configuration_ =
            &ElectrostaticConfigurationLibrary<dim, Number>::select(
                electrostatic_configuration_list_,
                parabolic_system_->electrostatic_configuration());
      };

      this->parse_parameters_call_back.connect(populate);
      populate();
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    void ParabolicModule<HyperbolicDescription, dim, Number>::prepare()
    {
      RYUJIN_DEBUG_ANNOUNCE();
      /*
       * The cycle_ variabe is only used for gmg reinitialization, simply
       * reset it to zero on prepare().
       */
      cycle_ = 0;

      const auto &discretization = offline_data_->discretization();
      AssertThrow(discretization.ansatz() == Ansatz::dg_q1 ||
                      discretization.ansatz() == Ansatz::cg_q1,
                  dealii::ExcMessage("The Euler-Poisson module currently only "
                                     "supports cG/dg Q1 finite elements."));

      AssertThrow(!discretization.dof_handler().has_hp_capabilities(),
                  dealii::ExcMessage(
                      "The Euler-Poisson module currently does not support "
                      "DoFHandlers set up with hp capabilities."));

      potential_initialized_ = false;

      /*
       * (Re)initialize matrix free object:
       */

      typename MatrixFree<dim, Number>::AdditionalData additional_data;
      additional_data.tasks_parallel_scheme =
          MatrixFree<dim, Number>::AdditionalData::none;

      // First index CG, second index hyperbolic ansatz
      std::vector<const dealii::DoFHandler<dim> *> dof_handlers = {
          &discretization.dof_handler_cg(), &discretization.dof_handler()};

      create_constraints();
      std::vector<const dealii::AffineConstraints<Number> *>
          affine_constraints = {&affine_constraints_potential_,
                                &offline_data_->affine_constraints()};

      // First index full quadrature, second index lumped quadrature
      std::vector<dealii::Quadrature<1>> quadratures = {
          discretization.quadrature_1d()[0],
          discretization.nodal_quadrature_1d()[0]};

      matrix_free_.reinit(discretization.mapping(),
                          dof_handlers,
                          affine_constraints,
                          quadratures,
                          additional_data);

      /*
       * (Re)initialize operators and preconditioners:
       */

      laplace_operator_.initialize(matrix_free_);
      laplace_operator_.compute_diagonal(diagonal_preconditioner_);
      update_operator_.initialize(matrix_free_, density_, magnetic_field_);

      typename decltype(multigrid_preconditioner_)::MultigridParameters
          parameters{gmg_max_iter_,
                     gmg_smoother_range_,
                     gmg_smoother_max_eig_,
                     gmg_smoother_degree_,
                     gmg_smoother_n_cg_iter_,
                     gmg_min_level_,
                     tolerance_};

      multigrid_preconditioner_.initialize(
          *offline_data_,
          selected_electrostatic_configuration_->dirichlet_boundaries(),
          parameters);

      /*
       * (Re)initialize auxiliary vectors:
       */

      const auto &potential_partitioner =
          matrix_free_.get_dof_info(0).vector_partitioner;
      potential_rhs_.reinit(potential_partitioner);

      const auto &scalar_partitioner =
          matrix_free_.get_dof_info(1).vector_partitioner;
      density_.reinit(scalar_partitioner);
      background_density_.reinit(scalar_partitioner);

      magnetic_field_.reinit(dim == 2 ? 1 : dim);
      for (unsigned int i = 0; i < magnetic_field_.n_blocks(); ++i)
        magnetic_field_.block(i).reinit(scalar_partitioner);

      for (auto *it : {&velocity_rhs_,
                       &stage_velocity_increment_,
                       &stage_flux_,
                       &stage_gradient_}) {
        it->reinit(dim);
        for (unsigned int i = 0; i < dim; ++i)
          it->block(i).reinit(scalar_partitioner);
        it->collect_sizes();
      }

      /*
       * Populate background fields. The vectors have just been
       * reinitialized, so invalidate the times they were populated for:
       */

      t_background_density_ = std::numeric_limits<Number>::lowest();
      t_magnetic_field_ = std::numeric_limits<Number>::lowest();

      if (!selected_electrostatic_configuration_->is_time_dependent()) {
        update_background_density(Number(0.));
        update_magnetic_field(Number(0.));
      }
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    void
    ParabolicModule<HyperbolicDescription, dim, Number>::reinit_state_vector(
        StateVector<Number> &state_vector) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

      auto &[U, Q, U_dynamic, Q_dynamic] = state_vector;

      /* The potential and its time derivative, see step(): */
      U_dynamic.resize(1);
      Q_dynamic.resize(1);

      const auto &partitioner = matrix_free_.get_dof_info(0).vector_partitioner;
      U_dynamic[0].reinit_with_scalar_partitioner(partitioner, 1);
      U_dynamic[0].deal_ii_vector() = 0.;
      Q_dynamic[0].reinit_with_scalar_partitioner(partitioner, 1);
      Q_dynamic[0].deal_ii_vector() = 0.;
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    void
    ParabolicModule<HyperbolicDescription, dim, Number>::prepare_state_vector(
        StateVector<Number> &state_vector, Number t) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

      AssertThrow(gauss_law_restart_strategy_ !=
                      GaussLawRestartStrategy::correction,
                  dealii::ExcNotImplemented());

      /*
       * Check whether the potential has been populated by a solution transfer:
       */

      if (!potential_initialized_) {
        copy_to_memory_space<dealii::MemorySpace::Host>(
            std::as_const(state_vector), StateVectorPart::dynamic_state);
        const auto &phi = std::as_const(state_vector).dynamic_state[0];
        potential_initialized_ = !phi.deal_ii_vector().all_zero();
      }

      /*
       * We (re)compute the potential (and enforce the magnetic drift
       * velocity) if it is not initialized, and recompute it on every
       * step if the restart strategy is set to full_restart or
       * static_full_restart.
       */

      if (!potential_initialized_ ||
          (gauss_law_restart_strategy_ ==
           GaussLawRestartStrategy::full_restart) ||
          (gauss_law_restart_strategy_ ==
           GaussLawRestartStrategy::static_full_restart)) {

        compute_potential(t, state_vector);

        if (!potential_initialized_ &&
            parabolic_system_->magnetic_drift_limit())
          enforce_magnetic_drift_velocity(state_vector);
        potential_initialized_ = true;
      }
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    Number
    ParabolicModule<HyperbolicDescription, dim, Number>::backward_euler_step(
        const StateVector<Number> &old_state_vector,
        StageVectors stage_state_vectors,
        [[maybe_unused]] StageWeights stage_weights_explicit,
        StageWeights stage_weights_implicit,
        StateVector<Number> &new_state_vector,
        Number t,
        Number tau,
        Number /*tau_max*/) const
    {
      const auto stages = stage_state_vectors.size();
      AssertDimension(stage_weights_explicit.size(), stages);
      AssertDimension(stage_weights_implicit.size(), stages + 1);
      Assert(stage_weights_implicit.back() != Number(0.),
             dealii::ExcInternalError());

      step(old_state_vector,
           stage_state_vectors,
           stage_weights_implicit.first(stages),
           stage_weights_implicit.back(),
           new_state_vector,
           t,
           tau);

      return tau;
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    Number
    ParabolicModule<HyperbolicDescription, dim, Number>::stage_combination_step(
        const StateVector<Number> &old_state_vector,
        StageVectors stage_state_vectors,
        [[maybe_unused]] StageWeights stage_weights_explicit,
        StageWeights stage_weights_implicit,
        StateVector<Number> &new_state_vector,
        Number t,
        Number tau) const
    {
      [[maybe_unused]] const auto stages = stage_state_vectors.size();
      AssertDimension(stage_weights_explicit.size(), stages);
      AssertDimension(stage_weights_implicit.size(), stages);

      step(old_state_vector,
           stage_state_vectors,
           stage_weights_implicit,
           Number(0.),
           new_state_vector,
           t,
           tau);

      return tau;
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    void ParabolicModule<HyperbolicDescription, dim, Number>::
        print_solver_statistics(std::ostream &output) const
    {
      output << "        [ " << std::setprecision(2) << std::fixed //
             << n_iterations_gauss_ << " GMG gauss -- "            //
             << n_iterations_step_ << " GMG step ]" << std::endl;
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    void
    ParabolicModule<HyperbolicDescription, dim, Number>::create_constraints()
    {
      RYUJIN_DEBUG_ANNOUNCE();

      const auto &discretization = offline_data_->discretization();
      const auto &dof_handler = discretization.dof_handler_cg();

      affine_constraints_potential_.clear();

      const auto locally_relevant =
          DoFTools::extract_locally_relevant_dofs(dof_handler);

      const IndexSet &locally_owned = dof_handler.locally_owned_dofs();
      affine_constraints_potential_.reinit(locally_owned, locally_relevant);

      DoFTools::make_hanging_node_constraints(discretization.dof_handler_cg(),
                                              affine_constraints_potential_);

      /*
       * Enforce periodic boundary conditions. We assume that the mesh is in
       * "normal configuration."
       */

      const auto &periodic_faces =
          discretization.triangulation().get_periodic_face_map();

      for (const auto &[left, value] : periodic_faces) {
        const auto &[right, orientation] = value;

        /*
         * The periodic face map also pairs every active child face of a
         * refined face with the coarser partner face. Skip these entries:
         * make_periodicity_constraints() would identify the non-matching
         * faces one to one and create cyclic constraints. The constraints
         * are created from the opposite entry that pairs the coarse face
         * with the refined (parent) face.
         */
        if (left.first->level() > right.first->level())
          continue;

        typename DoFHandler<dim>::cell_iterator dof_cell_left(
            &left.first->get_triangulation(),
            left.first->level(),
            left.first->index(),
            &dof_handler);

        typename DoFHandler<dim>::cell_iterator dof_cell_right(
            &right.first->get_triangulation(),
            right.first->level(),
            right.first->index(),
            &dof_handler);

        if constexpr (std::is_same_v<Number, double>) {
          DoFTools::make_periodicity_constraints(
              dof_cell_left->face(left.second),
              dof_cell_right->face(right.second),
              affine_constraints_potential_,
              ComponentMask(),
              orientation);
        } else {
          AssertThrow(false, dealii::ExcNotImplemented());
          __builtin_trap();
        }
      }

      for (const auto &it :
           selected_electrostatic_configuration_->dirichlet_boundaries())
        DoFTools::make_zero_boundary_constraints(
            discretization.dof_handler_cg(), it, affine_constraints_potential_);

      affine_constraints_potential_.close();
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    void ParabolicModule<HyperbolicDescription, dim, Number>::
        update_background_density(const Number t) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

      /*
       * Skip updating the background density if t > 0 and if the fields
       * are time independent:
       */
      if (!selected_electrostatic_configuration_->is_time_dependent() &&
          (t > Number(0.)))
        return;

      /*
       * Skip updating if we have already populated the background density
       * for the chosen time t.
       */
      if (std::abs(t_background_density_ - t) < 1.e-12)
        return;

#ifdef DEBUG_OUTPUT
      std::cout << "        updating to t = " << t << std::endl;
#endif

      ComputingTimer::Scope scope("time step [X]   - interpolate data vectors");

      const auto &discretization = offline_data_->discretization();
      background_density_.zero_out_ghost_values();
      dealii::VectorTools::interpolate(
          discretization.mapping(),
          discretization.dof_handler(),
          dealii::ScalarFunctionFromFunctionObject<dim, Number>(
              [&](const dealii::Point<dim> &p) {
                return selected_electrostatic_configuration_
                    ->background_density(p, t);
              }),
          background_density_);
      background_density_.update_ghost_values();

      t_background_density_ = t;
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    void
    ParabolicModule<HyperbolicDescription, dim, Number>::update_magnetic_field(
        const Number t) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

      /*
       * Skip updating the background density if t > 0 and if the fields
       * are time independent:
       */
      if (!selected_electrostatic_configuration_->is_time_dependent() &&
          (t > Number(0.)))
        return;

      /*
       * Skip updating if we have already populated the background density
       * for the chosen time t.
       */
      if (std::abs(t_magnetic_field_ - t) < 1.e-12)
        return;

#ifdef DEBUG_OUTPUT
      std::cout << "        updating to t = " << t << std::endl;
#endif

      ComputingTimer::Scope scope("time step [X]   - interpolate data vectors");

      const auto &discretization = offline_data_->discretization();
      for (unsigned int k = 0; k < (dim == 2 ? 1 : dim); ++k) {
        magnetic_field_.block(k).zero_out_ghost_values();
        dealii::VectorTools::interpolate(
            discretization.mapping(),
            discretization.dof_handler(),
            to_function<dim, Number>(
                [&](const dealii::Point<dim> &p) {
                  return selected_electrostatic_configuration_->magnetic_field(
                      p, t);
                },
                k),
            magnetic_field_.block(k));
      }
      magnetic_field_.update_ghost_values();

      t_magnetic_field_ = t;
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    void ParabolicModule<HyperbolicDescription, dim, Number>::compute_potential(
        const Number t, StateVector<Number> &state_vector) const
    {
      RYUJIN_DEBUG_ANNOUNCE();
      using HostSpace = dealii::MemorySpace::Host;

      copy_to_memory_space<HostSpace>(std::as_const(state_vector),
                                      StateVectorPart::state);
      move_to_memory_space<HostSpace>(state_vector,
                                      StateVectorPart::dynamic_state);

      const auto U_view =
          std::as_const(state_vector).state.template view<problem_dimension>();
      auto &U_dynamic = state_vector.dynamic_state;
      auto &potential = U_dynamic[0].deal_ii_vector();

      const unsigned int n_owned = offline_data_->n_locally_owned();

      constexpr unsigned int order_fe = 1;
      constexpr unsigned int order_quad = 2;

      /*
       * -----------------------------------------------------------------------
       * Step 1a: build right hand side for Gauss law
       * -----------------------------------------------------------------------
       */

      ComputingTimer::Scope scope("time step [P] 1 - enforce Gauss law");

      update_background_density(t);

      const auto body_copy = [&](auto sentinel, unsigned int i) {
        using T = decltype(sentinel);
        const auto view = hyperbolic_system_->template view<dim, T>();
        const auto U_i = U_view.template read_tensor<T>(i);
        const auto rho_i = view.density(U_i);
        write_entry<T>(density_, rho_i, i);
      };

      cpu_simd_loop<Number>(
          "time_step_parabolic_1a", body_copy, 0, n_owned, n_owned);

      density_.update_ghost_values();

      const auto body_matrix_free = [this](const auto &data,
                                           auto &dst,
                                           const auto &src,
                                           const auto range) {
        FEEvaluation<dim, order_fe, order_quad, /*components*/ 1, Number>
            fee_potential(data, /*CG*/ 0, /*lumped quadrature*/ 1);
        FEEvaluation<dim, order_fe, order_quad, /*components*/ 1, Number>
            fee_density(data, /*hyperbolic*/ 1, /*lumped quadrature*/ 1);
        FEEvaluation<dim, order_fe, order_quad, /*components*/ 1, Number>
            fee_background(data, /*hyperbolic*/ 1, /*lumped quadrature*/ 1);


        const Number alpha = parabolic_system_->alpha();

        for (unsigned int cell = range.first; cell < range.second; ++cell) {
          fee_potential.reinit(cell);
          fee_density.reinit(cell);
          fee_background.reinit(cell);

          fee_density.gather_evaluate(src, dealii::EvaluationFlags::values);
          fee_background.gather_evaluate(background_density_,
                                         dealii::EvaluationFlags::values);

          for (unsigned int q = 0; q < fee_potential.n_q_points; ++q) {
            const auto density_q = fee_density.get_value(q);
            const auto background_q = fee_background.get_value(q);

            const auto value = alpha * (density_q + background_q);
            fee_potential.submit_value(value, q);
          }
          fee_potential.integrate_scatter(dealii::EvaluationFlags::values, dst);
        }
      };

      matrix_free_.template cell_loop<ScalarHostVector<Number>,
                                      ScalarHostVector<Number>>(
          body_matrix_free,
          potential_rhs_,
          density_,
          /*zero destination*/ true);

      /*
       * -----------------------------------------------------------------------
       * Step 1b: solve Poisson problem
       * -----------------------------------------------------------------------
       */

      matrix_free_.get_affine_constraints(0).distribute(potential);
      matrix_free_.get_affine_constraints(0).set_zero(potential_rhs_);

      const auto tolerance =
          (tolerance_linfty_norm_ ? potential_rhs_.linfty_norm()
                                  : potential_rhs_.l2_norm()) *
          tolerance_;

      typename dealii::SolverCG<ScalarHostVector<Number>>::AdditionalData
          solver_data;

      try {
        SolverControl solver_control(gmg_max_iter_, tolerance);
        dealii::SolverCG<ScalarHostVector<Number>> solver(solver_control,
                                                          solver_data);
        solver.solve(laplace_operator_,
                     potential,
                     potential_rhs_,
                     multigrid_preconditioner_);


        if (potential_initialized_) {
          /* update exponential moving average */
          n_iterations_gauss_ =
              0.9 * n_iterations_gauss_ + 0.1 * solver_control.last_step();
        } else {
          n_iterations_gauss_ = solver_control.last_step();
        }

      } catch (SolverControl::NoConvergence &) {
        SolverControl solver_control(1000, tolerance);
        dealii::SolverCG<ScalarHostVector<Number>> solver(solver_control,
                                                          solver_data);

        solver.solve(laplace_operator_,
                     potential,
                     potential_rhs_,
                     diagonal_preconditioner_);

        if (potential_initialized_) {
          /* update exponential moving average */
          n_iterations_gauss_ *= 0.9;
          n_iterations_gauss_ +=
              0.1 * gmg_max_iter_ + 0.1 * solver_control.last_step();
        } else {
          n_iterations_gauss_ = gmg_max_iter_ + solver_control.last_step();
        }

        /* update exponential moving average, counting also GMG iterations */
      }

      matrix_free_.get_affine_constraints(0).distribute(potential);
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    void ParabolicModule<HyperbolicDescription, dim, Number>::
        enforce_magnetic_drift_velocity(StateVector<Number> &state_vector) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

      using HostSpace = dealii::MemorySpace::Host;

      move_to_memory_space<HostSpace>(state_vector, StateVectorPart::state);
      copy_to_memory_space<HostSpace>(std::as_const(state_vector),
                                      StateVectorPart::dynamic_state);

      const auto U_view = state_vector.state.template view<problem_dimension>();
      const auto &U_dynamic = std::as_const(state_vector).dynamic_state;
      const auto &potential = U_dynamic[0].deal_ii_vector();

      const unsigned int n_owned = offline_data_->n_locally_owned();

      const auto lumped_mass_matrix_inverse_view =
          offline_data_->lumped_mass_matrix_inverse().template view<1>();

      constexpr unsigned int order_fe = 1;
      constexpr unsigned int order_quad = 2;

      /*
       * -----------------------------------------------------------------------
       * Step 1c: enforce magnetic drift velocity
       * -----------------------------------------------------------------------
       */

      update_magnetic_field(Number(0.));

      /* Project gradient of potential into velocity space: */

      const auto body_velocity =
          [](const auto &data, auto &dst, const auto &src, const auto range) {
            FEEvaluation<dim, order_fe, order_quad, /*components*/ 1, Number>
                fee_pot(data, /*CG*/ 0, /*lumped quadrature*/ 1);
            FEEvaluation<dim, order_fe, order_quad, /*components*/ dim, Number>
                fee_vel(data, /*hyperbolic*/ 1, /*lumped quadrature*/ 1);

            for (unsigned int cell = range.first; cell < range.second; ++cell) {
              fee_pot.reinit(cell);
              fee_vel.reinit(cell);

              fee_pot.gather_evaluate(src, dealii::EvaluationFlags::gradients);
              for (unsigned int q = 0; q < fee_pot.n_q_points; ++q) {
                fee_vel.submit_value(fee_pot.get_gradient(q), q);
              }
              fee_vel.integrate_scatter(dealii::EvaluationFlags::values, dst);
            }
          };

      matrix_free_
          .template cell_loop<BlockHostVector, ScalarHostVector<Number>>(
              body_velocity,
              velocity_rhs_,
              potential,
              /*zero destination*/ true);

      const auto body = [&](auto sentinel, unsigned int i) {
        using T = decltype(sentinel);
        const auto view = hyperbolic_system_->template view<dim, T>();

        const auto m_i_inv =
            lumped_mass_matrix_inverse_view.template read_entry<T>(i);

        auto U_i = U_view.template read_tensor<T>(i);
        const auto rho_i = view.density(U_i);
        const auto m_i = view.momentum(U_i);
        const auto v_i = m_i / rho_i;

        dealii::Tensor<1, (dim == 2 ? 1 : dim), T> magnetic_field;
        for (unsigned int d = 0; d < (dim == 2 ? 1 : dim); ++d)
          magnetic_field[d] = read_entry<T>(magnetic_field_.block(d), i);

        dealii::Tensor<1, dim, T> grad_phi;
        for (unsigned int d = 0; d < dim; ++d)
          grad_phi[d] = m_i_inv * read_entry<T>(velocity_rhs_.block(d), i);

        auto new_v_i = v_i;

        if constexpr (dim == 2) {
          new_v_i = -magnetic_field[0] * cross_product_2d(grad_phi) /
                    magnetic_field.norm_square();

        } else if constexpr (dim == 3) {
          new_v_i = -cross_product_3d(grad_phi, magnetic_field) /
                    magnetic_field.norm_square();
        }

        for (unsigned int d = 0; d < dim; ++d)
          U_i[1 + d] = rho_i * new_v_i[d];

        /* Update the total energy accordingly: */
        if constexpr (Concept::HasEnergyEquation<View>)
          U_i[1 + dim] +=
              Number(0.5) * rho_i * (new_v_i.norm_square() - v_i.norm_square());

        U_view.template write_tensor<T>(U_i, i);
      };

      cpu_simd_loop<Number>(
          "time_step_parabolic_1c", body, 0, n_owned, n_owned);
    }


    template <typename HyperbolicDescription, int dim, typename Number>
    void ParabolicModule<HyperbolicDescription, dim, Number>::step(
        const StateVector<Number> &old_state_vector,
        StageVectors stage_state_vectors,
        StageWeights stage_weights,
        const Number weight,
        StateVector<Number> &new_state_vector,
        Number t,
        Number tau) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

#ifdef DEBUG_OUTPUT
      std::cout << "        perform time-step with tau = " << tau << std::endl;
#endif

      /* The effective step size of the implicit operator: */
      const Number tau_implicit = tau * weight;

      /* Whether the stage state vectors contribute to the right hand side: */
      const bool have_stages =
          std::any_of(stage_weights.begin(),
                      stage_weights.end(),
                      [](const Number w) { return w != Number(0.); });

      /*
       * Whether we solve for the new potential. Without an implicit
       * contribution of the new state the potential is formed with the
       * time derivatives of the stages, unless the derivative of the first
       * stage state vector is needed (it is not known), or the background
       * density is time dependent (its change over this step enters the
       * right hand side).
       */
      const bool solve_potential =
          weight != Number(0.) ||
          (!stage_weights.empty() && stage_weights.front() != Number(0.)) ||
          selected_electrostatic_configuration_->is_time_dependent();

      const Number alpha = parabolic_system_->alpha();

      using HostSpace = dealii::MemorySpace::Host;

      copy_to_memory_space<HostSpace>(old_state_vector,
                                      StateVectorPart::state,
                                      StateVectorPart::dynamic_state);
      move_to_memory_space<HostSpace>(new_state_vector,
                                      StateVectorPart::dynamic_state,
                                      StateVectorPart::dynamic_precomputed);

      const auto &old_U = old_state_vector.state;
      const auto old_U_view = old_U.template view<problem_dimension>();
      const auto &old_U_dynamic = old_state_vector.dynamic_state;
      const auto &old_potential = old_U_dynamic[0].deal_ii_vector();

      auto &new_U = new_state_vector.state;
      auto &new_U_dynamic = new_state_vector.dynamic_state;
      auto &new_potential = new_U_dynamic[0].deal_ii_vector();

      const unsigned int n_owned = offline_data_->n_locally_owned();

      const auto lumped_mass_matrix_inverse_view =
          offline_data_->lumped_mass_matrix_inverse().template view<1>();

      constexpr unsigned int order_fe = 1;
      constexpr unsigned int order_quad = 2;

      /* Project the gradient of a potential into velocity space: */

      const auto body_gradient =
          [](const auto &data, auto &dst, const auto &src, const auto range) {
            FEEvaluation<dim, order_fe, order_quad, /*components*/ 1, Number>
                fee_pot(data, /*CG*/ 0, /*lumped quadrature*/ 1);
            FEEvaluation<dim, order_fe, order_quad, /*components*/ dim, Number>
                fee_vel(data, /*hyperbolic*/ 1, /*lumped quadrature*/ 1);

            for (unsigned int cell = range.first; cell < range.second; ++cell) {
              fee_pot.reinit(cell);
              fee_vel.reinit(cell);

              fee_pot.gather_evaluate(src, dealii::EvaluationFlags::gradients);
              for (unsigned int q = 0; q < fee_pot.n_q_points; ++q) {
                fee_vel.submit_value(fee_pot.get_gradient(q), q);
              }
              fee_vel.integrate_scatter(dealii::EvaluationFlags::values, dst);
            }
          };

      /* Query the magnetic field at the time t + tau: */
      update_magnetic_field(t + tau);

      /*
       * Collect the contributions of the stages. For a stage with velocity
       * v^k, potential phi^k, and implicit weight w_k we record the
       * velocity increment
       *
       *   tau w_k (- B^{-1} grad phi^k + L v^k),
       *
       * where L denotes the Lorentz force with B_n = I - tau L, and the
       * flux tau w_k rho v^k entering the potential update.
       */

      if (have_stages) {
        stage_velocity_increment_ = Number(0.);
        stage_flux_ = Number(0.);

        for (std::size_t k = 0; k < stage_state_vectors.size(); ++k) {
          const Number weight = stage_weights[k];
          if (weight == Number(0.))
            continue;

          const auto &stage_state_vector = stage_state_vectors[k].get();
          copy_to_memory_space<HostSpace>(stage_state_vector,
                                          StateVectorPart::state,
                                          StateVectorPart::dynamic_state,
                                          StateVectorPart::dynamic_precomputed);
          const auto stage_U_view =
              stage_state_vector.state.template view<problem_dimension>();

          matrix_free_
              .template cell_loop<BlockHostVector, ScalarHostVector<Number>>(
                  body_gradient,
                  stage_gradient_,
                  stage_state_vector.dynamic_state[0].deal_ii_vector(),
                  /*zero destination*/ true);

          const auto body_stage = [&](auto sentinel, unsigned int i) {
            using T = decltype(sentinel);
            const auto view = hyperbolic_system_->template view<dim, T>();
            const T factor = tau * weight;

            const auto m_i_inv =
                lumped_mass_matrix_inverse_view.template read_entry<T>(i);
            const auto rho_i =
                view.density(old_U_view.template read_tensor<T>(i));

            const auto U_i = stage_U_view.template read_tensor<T>(i);
            const auto v_i = view.momentum(U_i) / view.density(U_i);

            dealii::Tensor<1, (dim == 2 ? 1 : dim), T> magnetic_field;
            for (unsigned int d = 0; d < (dim == 2 ? 1 : dim); ++d)
              magnetic_field[d] = read_entry<T>(magnetic_field_.block(d), i);

            /* tau w_k L v^k = v^k - (I - tau w_k L) v^k: */
            const auto lorentz = v_i - apply_B_n(magnetic_field, factor, v_i);

            for (unsigned int d = 0; d < dim; ++d) {
              const auto grad_phi =
                  m_i_inv * read_entry<T>(stage_gradient_.block(d), i);
              const auto increment =
                  read_entry<T>(stage_velocity_increment_.block(d), i);
              write_entry<T>(stage_velocity_increment_.block(d),
                             increment - factor * grad_phi + lorentz[d],
                             i);
              const auto flux = read_entry<T>(stage_flux_.block(d), i);
              write_entry<T>(
                  stage_flux_.block(d), flux + factor * rho_i * v_i[d], i);
            }
          };

          cpu_simd_loop<Number>(
              "time_step_parabolic_2", body_stage, 0, n_owned, n_owned);
        }
      }

      /*
       * Initialize the new potential with the old one:
       */

      new_potential = old_potential;

      /*
       * If the Gauss law restart strategy is "static full restart" or
       * "static no restart", we skip updating the potential.
       */
      const bool update_potential =
          (gauss_law_restart_strategy_ !=
           GaussLawRestartStrategy::static_no_restart) &&
          (gauss_law_restart_strategy_ !=
           GaussLawRestartStrategy::static_full_restart);

      auto &new_derivative =
          new_state_vector.dynamic_precomputed[0].deal_ii_vector();

      if (update_potential && !solve_potential) {
        /*
         * Form the new potential with the time derivatives of the stages:
         */
        for (std::size_t k = 0; k < stage_state_vectors.size(); ++k)
          if (stage_weights[k] != Number(0.))
            new_potential.add(tau * stage_weights[k],
                              stage_state_vectors[k]
                                  .get()
                                  .dynamic_precomputed[0]
                                  .deal_ii_vector());
      }

      if (update_potential && solve_potential) {

        /*
         * ---------------------------------------------------------------------
         * Step 2a: build right hand side for potential update
         *
         * The right-hand side reads:
         *   (\nabla \varphi^n, \nabla \chi) +
         *   \tau \alpha \langle \rho^n B^{-1} v^n, \nabla \chi \rangle
         *
         * In case of a time-dependent background density, we add a term
         * \alpha \langle \rho_b(t + \tau) - \rho_b(t), \chi \rangle to
         * account for the time dependence. This ensures that we are
         * consistent with the Gauß law involution "-\Delta \varphi^{n+1} =
         * \alpha \rho^{n+1}."
         * ---------------------------------------------------------------------
         */

        ComputingTimer::Scope scope("time step [P] 2 - update potential");

        /*
         * Write out density and assemble velocity part. We need density_
         * to be set to the correct density for UpdateOperator::vmult()
         */

        const auto body_copy = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);
          const auto view = hyperbolic_system_->template view<dim, T>();

          const auto U_i = old_U_view.template read_tensor<T>(i);
          const auto rho_i = view.density(U_i);
          const auto m_i = view.momentum(U_i);

          dealii::Tensor<1, (dim == 2 ? 1 : dim), T> magnetic_field;
          for (unsigned int d = 0; d < (dim == 2 ? 1 : dim); ++d)
            magnetic_field[d] = read_entry<T>(magnetic_field_.block(d), i);

          auto v_i = m_i / rho_i;
          if (have_stages)
            for (unsigned int d = 0; d < dim; ++d)
              v_i[d] += read_entry<T>(stage_velocity_increment_.block(d), i);

          auto velocity_rhs =
              tau_implicit * alpha * rho_i *
              apply_B_n_inverse(magnetic_field, tau_implicit, v_i);
          if (have_stages)
            for (unsigned int d = 0; d < dim; ++d)
              velocity_rhs[d] += alpha * read_entry<T>(stage_flux_.block(d), i);

          write_entry<T>(density_, rho_i, i);
          for (unsigned int d = 0; d < dim; ++d)
            write_entry<T>(velocity_rhs_.block(d), velocity_rhs[d], i);
        };

        cpu_simd_loop<Number>(
            "time_step_parabolic_2a", body_copy, 0, n_owned, n_owned);

        density_.update_ghost_values();

        /* Apply Laplace operator to right hand side: */

        const auto body_laplace = [](const auto &data,
                                     auto &dst,
                                     const auto &src,
                                     const auto range) {
          FEEvaluation<dim, order_fe, order_quad, /*components*/ 1, Number> fee(
              data, /*CG*/ 0, /*full quadrature*/ 0);

          for (unsigned int cell = range.first; cell < range.second; ++cell) {
            fee.reinit(cell);
            fee.gather_evaluate(src, dealii::EvaluationFlags::gradients);

            for (unsigned int q = 0; q < fee.n_q_points; ++q) {
              const auto grad_potential = fee.get_gradient(q);
              fee.submit_gradient(grad_potential, q);
            }
            fee.integrate_scatter(dealii::EvaluationFlags::gradients, dst);
          }
        };

        matrix_free_.template cell_loop<ScalarHostVector<Number>,
                                        ScalarHostVector<Number>>(
            body_laplace,
            potential_rhs_,
            old_potential,
            /*zero destination*/ true);

        /* Apply Velocity contribution to right hand side: */

        const auto body_velocity = [](const auto &data,
                                      auto &dst,
                                      const auto &src,
                                      const auto range) {
          FEEvaluation<dim, order_fe, order_quad, /*components*/ 1, Number>
              fee_pot(data, /*CG*/ 0, /*lumped quadrature*/ 1);
          FEEvaluation<dim, order_fe, order_quad, /*components*/ dim, Number>
              fee_vel(data, /*hyperbolic*/ 1, /*lumped quadrature*/ 1);

          for (unsigned int cell = range.first; cell < range.second; ++cell) {
            fee_pot.reinit(cell);
            fee_vel.reinit(cell);

            fee_vel.gather_evaluate(src, dealii::EvaluationFlags::values);

            for (unsigned int q = 0; q < fee_pot.n_q_points; ++q) {
              if constexpr (dim == 1) {
                decltype(fee_pot.get_gradient(q)) velocity_rhs;
                velocity_rhs[0] = fee_vel.get_value(q);
                fee_pot.submit_gradient(velocity_rhs, q);
              } else {
                fee_pot.submit_gradient(fee_vel.get_value(q), q);
              }
            }
            fee_pot.integrate_scatter(dealii::EvaluationFlags::gradients, dst);
          }
        };

        matrix_free_
            .template cell_loop<ScalarHostVector<Number>, BlockHostVector>(
                body_velocity,
                potential_rhs_,
                velocity_rhs_,
                /*zero destination*/ false);

        /* Time-dependent background density: */

        if (selected_electrostatic_configuration_->is_time_dependent()) {

          /*
           * We add the change of the background density over the interval
           * [t, t + tau] of this step. Along the start stages of a
           * Runge-Kutta scheme these changes add up to the change over the
           * full time step, see
           * Interface::ParabolicModule::backward_euler_step().
           */

          /*
           * Subtract background density at time t:
           */

          update_background_density(t);

          Number factor = -alpha;

          const auto body = [&factor](const auto &data,
                                      auto &dst,
                                      const auto &src,
                                      const auto range) {
            FEEvaluation<dim, order_fe, order_quad, /*components*/ 1, Number>
                fee_potential(data, /*CG*/ 0, /*lumped quadrature*/ 1);
            FEEvaluation<dim, order_fe, order_quad, /*components*/ 1, Number>
                fee_background(data, /*hyperbolic*/ 1, /*lumped quadrature*/ 1);

            for (unsigned int cell = range.first; cell < range.second; ++cell) {
              fee_potential.reinit(cell);
              fee_background.reinit(cell);
              fee_background.gather_evaluate(src, EvaluationFlags::values);

              for (unsigned int q = 0; q < fee_potential.n_q_points; ++q) {
                const auto background_q = fee_background.get_value(q);
                fee_potential.submit_value(factor * background_q, q);
              }
              fee_potential.integrate_scatter(EvaluationFlags::values, dst);
            }
          };

          matrix_free_.template cell_loop<ScalarHostVector<Number>,
                                          ScalarHostVector<Number>>(
              body,
              potential_rhs_,
              background_density_,
              /*zero destination*/ false);

          /*
           * Add background density at time t + tau:
           */

          update_background_density(t + tau);

          factor *= -1.;

          matrix_free_.template cell_loop<ScalarHostVector<Number>,
                                          ScalarHostVector<Number>>(
              body,
              potential_rhs_,
              background_density_,
              /*zero destination*/ false);
        }

        /*
         * ---------------------------------------------------------------------
         * Step 2b: solve modified poisson problem
         * ---------------------------------------------------------------------
         */

        update_operator_.set_alpha(alpha);
        update_operator_.set_theta_tau(tau_implicit);

        matrix_free_.get_affine_constraints(0).distribute(new_potential);
        matrix_free_.get_affine_constraints(0).set_zero(potential_rhs_);

        const auto tolerance =
            (tolerance_linfty_norm_ ? potential_rhs_.linfty_norm()
                                    : potential_rhs_.l2_norm()) *
            tolerance_;

        typename dealii::SolverCG<ScalarHostVector<Number>>::AdditionalData
            solver_data;

        try {
          SolverControl solver_control(gmg_max_iter_, tolerance);
          dealii::SolverCG<ScalarHostVector<Number>> solver(solver_control,
                                                            solver_data);
          solver.solve(update_operator_,
                       new_potential,
                       potential_rhs_,
                       multigrid_preconditioner_);

          /* update exponential moving average */
          n_iterations_step_ =
              0.9 * n_iterations_step_ + 0.1 * solver_control.last_step();

        } catch (SolverControl::NoConvergence &) {
          SolverControl solver_control(1000, tolerance);
          dealii::SolverCG<ScalarHostVector<Number>> solver(solver_control,
                                                            solver_data);

          solver.solve(update_operator_,
                       new_potential,
                       potential_rhs_,
                       diagonal_preconditioner_);

          /* update exponential moving average, counting also GMG iterations */
          n_iterations_step_ *= 0.9;
          n_iterations_step_ +=
              0.1 * gmg_max_iter_ + 0.1 * solver_control.last_step();
        }

        matrix_free_.get_affine_constraints(0).distribute(new_potential);
      }

      /*
       * Recover the time derivative of the potential of the new state:
       */
      if (weight != Number(0.)) {
        new_derivative = new_potential;
        new_derivative -= old_potential;
        for (std::size_t k = 0; k < stage_state_vectors.size(); ++k)
          if (stage_weights[k] != Number(0.))
            new_derivative.add(-tau * stage_weights[k],
                               stage_state_vectors[k]
                                   .get()
                                   .dynamic_precomputed[0]
                                   .deal_ii_vector());
        new_derivative /= tau_implicit;
      }

      /*
       * ---------------------------------------------------------------------
       * Step 2c: update velocity vector field
       * ---------------------------------------------------------------------
       */

      /* Project gradient of potential into velocity space: */

      matrix_free_
          .template cell_loop<BlockHostVector, ScalarHostVector<Number>>(
              body_gradient,
              velocity_rhs_,
              new_potential,
              /*zero destination*/ true);

      /*
       * Now that we have written out the gradients, copy over the old
       * state vector:
       */

      new_U = old_U;
      move_to_memory_space<HostSpace>(new_U); /* invalidates default */
      const auto new_U_view = new_U.template view<problem_dimension>();

      /*
       * Update the momentum and total energy:
       */

      const auto body = [&](auto sentinel, unsigned int i) {
        using T = decltype(sentinel);
        const auto view = hyperbolic_system_->template view<dim, T>();

        const auto m_i_inv =
            lumped_mass_matrix_inverse_view.template read_entry<T>(i);

        const auto old_U_i = old_U_view.template read_tensor<T>(i);
        const auto rho_i = view.density(old_U_i);
        const auto old_m_i = view.momentum(old_U_i);
        const auto old_v_i = old_m_i / rho_i;

        dealii::Tensor<1, (dim == 2 ? 1 : dim), T> magnetic_field;
        for (unsigned int d = 0; d < (dim == 2 ? 1 : dim); ++d)
          magnetic_field[d] = read_entry<T>(magnetic_field_.block(d), i);

        dealii::Tensor<1, dim, T> grad_phi;
        for (unsigned int d = 0; d < dim; ++d)
          grad_phi[d] = m_i_inv * read_entry<T>(velocity_rhs_.block(d), i);

        auto rhs_v_i = old_v_i - tau_implicit * grad_phi;
        if (have_stages)
          for (unsigned int d = 0; d < dim; ++d)
            rhs_v_i[d] += read_entry<T>(stage_velocity_increment_.block(d), i);

        const auto new_v_i =
            apply_B_n_inverse(magnetic_field, tau_implicit, rhs_v_i);

        auto new_U_i = old_U_i;
        for (unsigned int d = 0; d < dim; ++d)
          new_U_i[1 + d] = rho_i * new_v_i[d];

        /* Update the total energy accordingly: */
        if constexpr (Concept::HasEnergyEquation<View>)
          new_U_i[1 + dim] += Number(0.5) * rho_i *
                              (new_v_i.norm_square() - old_v_i.norm_square());

        new_U_view.template write_tensor<T>(new_U_i, i);
      };

      cpu_simd_loop<Number>(
          "time_step_parabolic_2c", body, 0, n_owned, n_owned);
    }

  } // namespace EulerPoisson
} // namespace ryujin
