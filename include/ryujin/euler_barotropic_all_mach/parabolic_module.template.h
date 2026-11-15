//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2025 - 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/computing_timer.h>
#include <ryujin/base/convenience_macros.h>
#include <ryujin/base/loop.h>
#include <ryujin/base/simd.h>
#include <ryujin/discretization/discretization.h>
#include <ryujin/euler_barotropic_all_mach/elliptic_operator.h>
#include <ryujin/euler_barotropic_all_mach/parabolic_module.h>

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_update_flags.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/fe_evaluation.h>

#include <atomic>
#include <vector>

namespace ryujin
{
  namespace EulerBarotropicAllMach
  {
    using namespace dealii;

    template <int dim, typename Number>
    ParabolicModule<dim, Number>::ParabolicModule(
        const MPIEnsemble &mpi_ensemble,
        const OfflineData<dim, dim, Number> &offline_data,
        const HyperbolicSystem &hyperbolic_system,
        const ParabolicSystem & /*parabolic_system*/,
        const InitialValues &initial_values,
        const std::string &subsection /*= "ParabolicModule"*/)
        : Interface::ParabolicModule<dim, Number>(subsection)
        , mpi_ensemble_(mpi_ensemble)
        , hyperbolic_system_(&hyperbolic_system)
        , offline_data_(&offline_data)
        , initial_values_(&initial_values)
        , cycle_(0)
        , n_iterations_step_(0)
    {
      use_gmg_ = false;
      this->add_parameter("use multigrid",
                          use_gmg_,
                          "Use geometric multigrid for solving for potential");
      gmg_max_iter_ = 15;
      this->add_parameter("multigrid - max iter",
                          gmg_max_iter_,
                          "Maximal number of CG iterations with GMG smoother");

      gmg_smoother_range_ = 8.;
      this->add_parameter("multigrid - chebyshev range",
                          gmg_smoother_range_,
                          "Chebyshev smoother: eigenvalue range parameter");

      gmg_smoother_max_eig_ = 2.0;
      this->add_parameter("multigrid - chebyshev max eig",
                          gmg_smoother_max_eig_,
                          "Chebyshev smoother: maximal eigenvalue");

      gmg_smoother_degree_ = 3;
      this->add_parameter("multigrid - chebyshev degree",
                          gmg_smoother_degree_,
                          "Chebyshev smoother: degree");

      gmg_smoother_n_cg_iter_ = 10;
      this->add_parameter(
          "multigrid - chebyshev cg iter",
          gmg_smoother_n_cg_iter_,
          "Chebyshev smoother: number of CG iterations to approximate "
          "eigenvalue");

      gmg_min_level_ = 0;
      this->add_parameter(
          "multigrid - min level",
          gmg_min_level_,
          "Minimal mesh level to be visited in the geometric multigrid "
          "cycle where the coarse grid solver (Chebyshev) is called");

      tolerance_ = Number(1.0e-8);
      this->add_parameter(
          "tolerance", tolerance_, "Tolerance for linear solvers");

      tolerance_linfty_norm_ = false;
      this->add_parameter(
          "tolerance linfty norm",
          tolerance_linfty_norm_,
          "Use the l_infty norm instead of the l_2 norm for the "
          "stopping criterion");

      graph_viscosity_scaling_ = 1.;
      this->add_parameter(
          "graph viscosity scaling",
          graph_viscosity_scaling_,
          "Scaling factor in [0, 1] of the explicit graph viscosity substep "
          "after the correction step, which adds the speed deficit of the "
          "hyperbolic prediction scaled by an oscillation indicator of the "
          "momentum. The substep is skipped for a factor of zero");

      graph_viscosity_threshold_ = 0.1;
      this->add_parameter(
          "graph viscosity threshold",
          graph_viscosity_threshold_,
          "Threshold of the oscillation indicator below which the graph "
          "viscosity vanishes");
    }


    template <int dim, typename Number>
    void ParabolicModule<dim, Number>::prepare()
    {
      RYUJIN_DEBUG_ANNOUNCE();

      /*
       * The cycle_ variabe is only used for gmg reinitialization, simply
       * reset it to zero on prepare().
       */
      cycle_ = 0;
      const auto &discretization = offline_data_->discretization();
      AssertThrow(
          discretization.ansatz() == Ansatz::cg_q1 ||
              discretization.ansatz() == Ansatz::dg_q1,
          dealii::ExcMessage("The all-Mach parabolic module only supports "
                             "Q1 finite elements."));

      AssertThrow(
          !offline_data_->discretization().dof_handler().has_hp_capabilities(),
          dealii::ExcMessage("The all-Mach parabolic module does not support "
                             "DoFHandlers set up with hp capabilities."));


      /*
       * (Re)initialize matrix free object:
       */

      typename MatrixFree<dim, Number>::AdditionalData additional_data;
      additional_data.tasks_parallel_scheme =
          MatrixFree<dim, Number>::AdditionalData::none;
      additional_data.mapping_update_flags =
          (update_gradients | update_JxW_values | update_quadrature_points);
      additional_data.mapping_update_flags_inner_faces =
          (update_gradients | update_JxW_values | update_normal_vectors);
      additional_data.mapping_update_flags_boundary_faces =
          update_JxW_values | update_quadrature_points | update_normal_vectors;

      // First index CG, second index hyperbolic ansatz
      std::vector<const dealii::DoFHandler<dim> *> dof_handlers = {
          &offline_data_->discretization().dof_handler_cg(),
          &offline_data_->discretization().dof_handler()};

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
       * For a cG ansatz the support of a basis function of the hyperbolic
       * ansatz space spans several cells and the Darcy form has to be
       * assembled across cells:
       */
      const auto view = hyperbolic_system_->template view<dim, Number>();
      const auto mach_number = view.mach_number();
      elliptic_operator_.initialize(
          matrix_free_,
          mach_number,
          /*across cells*/ !offline_data_->have_discontinuous_ansatz());
      elliptic_operator_.set_data(rescaled_sound_speed_cg_, Number(0.));

      multigrid_parameters_ = {gmg_max_iter_,
                               gmg_smoother_range_,
                               gmg_smoother_max_eig_,
                               gmg_smoother_degree_,
                               gmg_smoother_n_cg_iter_,
                               gmg_min_level_,
                               tolerance_};

      multigrid_preconditioner_.initialize(
          *offline_data_, multigrid_parameters_, mach_number);

      /*
       * (Re)initialize auxiliary vectors:
       */

      const auto &potential_partitioner =
          matrix_free_.get_dof_info(0).vector_partitioner;

      delta_phi_.reinit(potential_partitioner);
      potential_.reinit(potential_partitioner);
      potential_rhs_.reinit(potential_partitioner);
      rescaled_sound_speed_cg_.reinit(potential_partitioner);

      const auto &scalar_partitioner =
          matrix_free_.get_dof_info(1).vector_partitioner;

      temp_dg_.reinit(scalar_partitioner);
      rho_w_.reinit(scalar_partitioner);
      delta_m_.reinit(dim);
      mass_flux_.reinit(dim);
      for (unsigned int d = 0; d < dim; ++d) {
        delta_m_.block(d).reinit(scalar_partitioner);
        mass_flux_.block(d).reinit(scalar_partitioner);
      }

      /*
       * For a cG ansatz on a mesh without hanging nodes the degrees of
       * freedom of the hyperbolic ansatz space and of the continuous space
       * of the potential coincide, and the nodal quadrature of the
       * product with a test function is diagonal, see nodal_product():
       */
      nodal_product_is_diagonal_ =
          !offline_data_->have_discontinuous_ansatz() &&
          !discretization.triangulation().has_hanging_nodes();

      const auto &hyperbolic_partitioner = offline_data_->scalar_partitioner();

      acoustic_cfl_.reinit(hyperbolic_partitioner);
      alpha_.reinit(hyperbolic_partitioner);
      for (auto *it : {&mean_difference_,
                       &mean_abs_difference_,
                       &mean_difference_min_,
                       &mean_difference_max_}) {
        it->reinit(dim);
        for (unsigned int d = 0; d < dim; ++d)
          it->block(d).reinit(hyperbolic_partitioner);
      }
    }


    template <int dim, typename Number>
    void ParabolicModule<dim, Number>::reinit_state_vector(
        StateVector<Number> &state_vector) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

      auto &V = state_vector.dynamic_state;
      V.resize(n_dynamic_state_vectors);

      const auto &partitioner =
          matrix_free_.get_dof_info(/* cg ansatz*/ 0).vector_partitioner;
      V[0].reinit_with_scalar_partitioner(partitioner, 1);
      V[0].deal_ii_vector() = 0.;

      /*
       * The full pressure law at the state, populated by
       * HyperbolicSystem::fill_precomputed_values():
       */
      auto &Q = state_vector.dynamic_precomputed;
      Q.resize(View::n_full_precomputed_values);
      const auto &scalar_partitioner = offline_data_->scalar_partitioner();
      for (auto &it : Q)
        it.reinit_with_scalar_partitioner(scalar_partitioner, 1);
    }


    template <int dim, typename Number>
    Number ParabolicModule<dim, Number>::backward_euler_step(
        const StateVector<Number> &old_state_vector,
        StageVectors stage_state_vectors,
        StageWeights stage_weights_explicit,
        StageWeights stage_weights_implicit,
        StateVector<Number> &new_state_vector,
        Number t,
        Number tau,
        Number /*tau_max*/) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

      const auto stages = stage_state_vectors.size();
      AssertDimension(stage_weights_implicit.size(), stages + 1);

      const auto w_ll = stage_weights_implicit.back();
      Assert(w_ll != Number(0.), dealii::ExcInternalError());

      assemble_stage_data(stage_state_vectors,
                          stage_weights_implicit.first(stages));
      step(old_state_vector,
           stage_state_vectors,
           stage_weights_explicit,
           new_state_vector,
           t,
           w_ll,
           tau);

      return tau;
    }


    template <int dim, typename Number>
    Number ParabolicModule<dim, Number>::stage_combination_step(
        const StateVector<Number> &old_state_vector,
        StageVectors stage_state_vectors,
        StageWeights stage_weights_explicit,
        StageWeights stage_weights_implicit,
        StateVector<Number> &new_state_vector,
        Number t,
        Number tau) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

      assemble_stage_data(stage_state_vectors, stage_weights_implicit);
      step(old_state_vector,
           stage_state_vectors,
           stage_weights_explicit,
           new_state_vector,
           t,
           Number(0.),
           tau);

      return tau;
    }


    template <int dim, typename Number>
    void ParabolicModule<dim, Number>::assemble_stage_data(
        StageVectors stage_state_vectors,
        StageWeights stage_weights_implicit) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

      using HostSpace = dealii::MemorySpace::Host;

      /*
       * The correction step is linearized around the old state U^n, which
       * has to be supplied as the first stage.
       */
      const int stages = stage_state_vectors.size();
      AssertThrow(
          stages >= 1,
          dealii::ExcMessage("The all-Mach parabolic module requires the old "
                             "state as first stage vector."));
      AssertDimension(stage_weights_implicit.size(), stages);

      /*
       * All stages have been prepared by the hyperbolic module: the state,
       * the precomputed values (holding the restricted pressure \tilde p
       * and the sound speed max(\tilde a, a)), and the values of the full
       * pressure law (the dynamic precomputed values holding P and A,
       * see HyperbolicSystem::fill_precomputed_values()) carry valid
       * ghost values.
       */
      for (int s = 0; s < stages; ++s)
        copy_to_memory_space<HostSpace>(stage_state_vectors[s].get(),
                                        StateVectorPart::state,
                                        StateVectorPart::precomputed,
                                        StateVectorPart::dynamic_state,
                                        StateVectorPart::dynamic_precomputed);

      const auto &full_n = stage_state_vectors[0].get().dynamic_precomputed;
      AssertDimension(full_n.size(), View::n_full_precomputed_values);
      const auto &P_n = full_n[0].deal_ii_vector();

      const unsigned int n_owned = offline_data_->n_locally_owned();
      const unsigned int n_owned_cg = offline_data_->discretization()
                                          .dof_handler_cg()
                                          .n_locally_owned_dofs();

#ifdef DEBUG_OUTPUT
      std::cout << "n stages: " << stages << "\n";
      for (int s = 0; s < stages; ++s)
        std::cout << "  stage (k): " << s
                  << ", w^i_{l,k} = " << stage_weights_implicit[s] << "\n";
#endif

      ComputingTimer::Scope scope(
          "time step [P] 0 - set up stage data and prediction");

      /*
       * The momentum and the potential of the prior stages with the
       * implicit weights,
       *   delta m   = sum_{k<l} w_{l,k} m^{n,k},
       *   delta phi = w_{l,0} \Pi P(rho^n) + sum_{0<k<l} w_{l,k} phi^{n,k}.
       * temp_dg_ holds w_{l,0} P(rho^n) for the nodal projection.
       */
      const auto compute_delta_m = [&](auto sentinel, unsigned int i) {
        using T = decltype(sentinel);
        const auto view = hyperbolic_system_->template view<dim, T>();

        Tensor<1, dim, T> delta_m_i;
        for (int k = 0; k < stages; ++k) {
          const auto U_k_view = stage_state_vectors[k]
                                    .get()
                                    .state.template view<problem_dimension>();
          const auto U_k_i = U_k_view.template read_tensor<T>(i);
          delta_m_i += stage_weights_implicit[k] * view.momentum(U_k_i);

          if (k == 0)
            write_entry<T>(
                temp_dg_, stage_weights_implicit[0] * read_entry<T>(P_n, i), i);
        }

        for (unsigned int d = 0; d < dim; ++d)
          write_entry<T>(delta_m_.block(d), delta_m_i[d], i);
      };

      cpu_simd_loop<Number>(
          "time_step_parabolic_0a", compute_delta_m, 0, n_owned, n_owned);

      delta_phi_ = Number(0.);
      nodal_product(delta_phi_, temp_dg_);

      const auto &lumped_mass = elliptic_operator_.lumped_mass();
      const auto compute_delta_phi = [&](auto sentinel, unsigned int i) {
        using T = decltype(sentinel);

        auto delta_phi_i =
            read_entry<T>(delta_phi_, i) / read_entry<T>(lumped_mass, i);
        for (int k = 1; k < stages; ++k) {
          const auto &V_k = stage_state_vectors[k].get().dynamic_state;
          const auto phi_k_i = read_entry<T>(V_k[0].deal_ii_vector(), i);
          delta_phi_i += stage_weights_implicit[k] * phi_k_i;
        }
        write_entry<T>(delta_phi_, delta_phi_i, i);
      };

      cpu_simd_loop<Number>("time_step_parabolic_0b",
                            compute_delta_phi,
                            0,
                            n_owned_cg,
                            n_owned_cg);

      affine_constraints_potential_.set_zero(delta_phi_);
      for (unsigned int d = 0; d < dim; ++d)
        offline_data_->affine_constraints().set_zero(delta_m_.block(d));
    }


    template <int dim, typename Number>
    void ParabolicModule<dim, Number>::create_constraints()
    {
      RYUJIN_DEBUG_ANNOUNCE();

      const auto &discretization = offline_data_->discretization();
      const auto &dof_handler = discretization.dof_handler_cg();

      affine_constraints_potential_.clear();

      const auto locally_relevant =
          DoFTools::extract_locally_relevant_dofs(dof_handler);

      const IndexSet &locally_owned = dof_handler.locally_owned_dofs();
      affine_constraints_potential_.reinit(locally_owned, locally_relevant);

      DoFTools::make_hanging_node_constraints(dof_handler,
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

      /* Do nothing here. We want Neumann conditions */
      affine_constraints_potential_.close();
    }


    template <int dim, typename Number>
    void ParabolicModule<dim, Number>::nodal_product(
        ScalarHostVector<Number> &dst,
        const ScalarHostVector<Number> &src) const
    {
      if (nodal_product_is_diagonal_) {
        /*
         * (f, z_k)_h = m^M_k f_k, where the lumped mass m^M_k vanishes
         * for constrained degrees of freedom (periodic boundaries) and
         * holds the combined mass of all periodic images otherwise:
         */
        const auto &lumped_mass = elliptic_operator_.lumped_mass();
        const unsigned int n_owned_cg = offline_data_->discretization()
                                            .dof_handler_cg()
                                            .n_locally_owned_dofs();
        AssertDimension(n_owned_cg, offline_data_->n_locally_owned());

        const auto product = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);
          write_entry<T>(dst,
                         read_entry<T>(dst, i) + read_entry<T>(lumped_mass, i) *
                                                     read_entry<T>(src, i),
                         i);
        };

        cpu_simd_loop<Number>(
            "time_step_parabolic_product", product, 0, n_owned_cg, n_owned_cg);
        return;
      }

      matrix_free_.template cell_loop<ScalarHostVector<Number>,
                                      ScalarHostVector<Number>>(
          [&](const auto &data, auto &dst, const auto &src, const auto range) {
            FEEvaluation<dim, order_fe, order_quad, 1, Number> fee_test(
                data, /*cg*/ 0, /*lumped quadrature*/ 1);
            FEEvaluation<dim, order_fe_hyp, order_quad, 1, Number> fee_src(
                data, /*hyp*/ 1, /*lumped quadrature*/ 1);

            for (unsigned int cell = range.first; cell < range.second; ++cell) {
              fee_test.reinit(cell);
              fee_src.reinit(cell);
              fee_src.gather_evaluate(src, EvaluationFlags::values);
              for (unsigned int q = 0; q < fee_test.n_q_points; ++q)
                fee_test.submit_value(fee_src.get_value(q), q);
              fee_test.integrate_scatter(EvaluationFlags::values, dst);
            }
          },
          dst,
          src,
          /*zero destination*/ false);
    }


    template <int dim, typename Number>
    void ParabolicModule<dim, Number>::nodal_interpolation(
        ScalarHostVector<Number> &dst,
        const ScalarHostVector<Number> &src) const
    {
      /*
       * For Q1 the points of the nodal (Gauss-Lobatto) quadrature are the
       * support points of the hyperbolic ansatz space, and FEEvaluation
       * numbers both lexicographically: the value at quadrature point q
       * is the q-th degree of freedom. Every degree of freedom of a
       * discontinuous ansatz belongs to a single locally owned cell, so we
       * can set the values directly:
       */
      Assert(offline_data_->have_discontinuous_ansatz(),
             dealii::ExcInternalError());

      matrix_free_.template cell_loop<ScalarHostVector<Number>,
                                      ScalarHostVector<Number>>(
          [&](const auto &data, auto &dst, const auto &src, const auto range) {
            FEEvaluation<dim, order_fe, order_quad, 1, Number> fee_src(
                data, /*cg*/ 0, /*lumped quadrature*/ 1);
            FEEvaluation<dim, order_fe_hyp, order_quad, 1, Number> fee_dst(
                data, /*hyp*/ 1, /*lumped quadrature*/ 1);
            AssertDimension(fee_dst.n_q_points, fee_dst.dofs_per_cell);

            for (unsigned int cell = range.first; cell < range.second; ++cell) {
              fee_src.reinit(cell);
              fee_dst.reinit(cell);
              fee_src.gather_evaluate(src, EvaluationFlags::values);
              for (unsigned int q = 0; q < fee_dst.n_q_points; ++q)
                fee_dst.submit_dof_value(fee_src.get_value(q), q);
              fee_dst.set_dof_values(dst);
            }
          },
          dst,
          src,
          /*zero destination*/ true);
    }


    template <int dim, typename Number>
    void ParabolicModule<dim, Number>::nodal_projection(
        ScalarHostVector<Number> &dst,
        const ScalarHostVector<Number> &src) const
    {
      dst = Number(0.);
      nodal_product(dst, src);
      divide_by_lumped_mass(dst, Number(1.));
      affine_constraints_potential_.set_zero(dst);
    }


    template <int dim, typename Number>
    void ParabolicModule<dim, Number>::divide_by_lumped_mass(
        ScalarHostVector<Number> &dst, const Number factor) const
    {
      const unsigned int n_owned_cg = offline_data_->discretization()
                                          .dof_handler_cg()
                                          .n_locally_owned_dofs();

      const auto &lumped_mass = elliptic_operator_.lumped_mass();
      const auto divide = [&](auto sentinel, unsigned int i) {
        using T = decltype(sentinel);
        const auto m_i = read_entry<T>(lumped_mass, i);
        write_entry<T>(dst, factor * read_entry<T>(dst, i) / m_i, i);
      };

      cpu_simd_loop<Number>(
          "time_step_parabolic_divide", divide, 0, n_owned_cg, n_owned_cg);
    }


    template <int dim, typename Number>
    void
    ParabolicModule<dim, Number>::weak_divergence(ScalarHostVector<Number> &dst,
                                                  const BlockHostVector &src,
                                                  const bool zero_dst) const
    {
      using VA = VectorizedArray<Number>;

      const auto cell_loop = [&](const auto &data,
                                 auto &dst,
                                 const auto &src,
                                 const auto cell_range) {
        /* Full quadrature, compatible with the c_ij matrix: */
        FEEvaluation<dim, order_fe_hyp, order_quad, dim, Number> fee_src(
            data, /*hyp*/ 1, /*full quadrature*/ 0);
        FEEvaluation<dim, order_fe, order_quad, 1, Number> fee_test(
            data, /*cg*/ 0, /*full quadrature*/ 0);

        for (unsigned int cell = cell_range.first; cell < cell_range.second;
             ++cell) {
          fee_test.reinit(cell);
          fee_src.reinit(cell);

          fee_src.gather_evaluate(src, EvaluationFlags::values);
          for (unsigned int q = 0; q < fee_test.n_q_points; ++q) {
            Tensor<1, dim, VA> value;
            if constexpr (dim == 1)
              value[0] = fee_src.get_value(q);
            else
              value = fee_src.get_value(q);
            fee_test.submit_gradient(value, q);
          }

          fee_test.integrate_scatter(EvaluationFlags::gradients, dst);
        }
      };

      const auto boundary_loop = [&](const auto &data,
                                     auto &dst,
                                     const auto &src,
                                     const auto face_range) {
        FEFaceEvaluation<dim, order_fe_hyp, order_quad, dim, Number> fee_src(
            data, true, /*hyp*/ 1, /*full quadrature*/ 0);
        FEFaceEvaluation<dim, order_fe, order_quad, 1, Number> fee_test(
            data, true, /*cg*/ 0, /*full quadrature*/ 0);

        for (unsigned int face = face_range.first; face < face_range.second;
             ++face) {
          fee_test.reinit(face);
          fee_src.reinit(face);

          fee_src.gather_evaluate(src, EvaluationFlags::values);
          for (unsigned int q = 0; q < fee_test.n_q_points; ++q) {
            Tensor<1, dim, VA> value;
            if constexpr (dim == 1)
              value[0] = fee_src.get_value(q);
            else
              value = fee_src.get_value(q);
            fee_test.submit_value(-(value * fee_test.normal_vector(q)), q);
          }

          fee_test.integrate_scatter(EvaluationFlags::values, dst);
        }
      };

      matrix_free_.template loop<ScalarHostVector<Number>, BlockHostVector>(
          cell_loop,
          [](const auto &, auto &, const auto &, const auto) {},
          boundary_loop,
          dst,
          src,
          zero_dst);
    }


    template <int dim, typename Number>
    void ParabolicModule<dim, Number>::step(
        const StateVector<Number> &old_state_vector,
        StageVectors stage_state_vectors,
        StageWeights stage_weights_explicit,
        StateVector<Number> &new_state_vector,
        Number t,
        Number w_ll,
        Number tau) const
    {
      RYUJIN_DEBUG_ANNOUNCE();

#ifdef DEBUG_OUTPUT
      std::cout << "        perform time-step with tau = " << tau << std::endl;
#endif

      using HostSpace = dealii::MemorySpace::Host;

      AssertDimension(stage_weights_explicit.size(),
                      stage_state_vectors.size());

      copy_to_memory_space<HostSpace>(old_state_vector, StateVectorPart::state);
      move_to_memory_space<HostSpace>(new_state_vector,
                                      StateVectorPart::dynamic_state);

      /* W^{n,l}: hyperbolic prediction */
      const auto &U_w = old_state_vector.state;

      /* U^{n,l}: End of stage correction */
      auto &new_U = new_state_vector.state;
      auto &new_V = new_state_vector.dynamic_state;
      auto &new_phi = new_V[0].deal_ii_vector();

      new_U = U_w;
      move_to_memory_space<HostSpace>(new_U); /* invalidates default */
      const auto new_U_view = new_U.template view<problem_dimension>();

      const unsigned int n_owned = offline_data_->n_locally_owned();
      const unsigned int n_internal = offline_data_->n_locally_internal();

      const unsigned int n_owned_cg = offline_data_->discretization()
                                          .dof_handler_cg()
                                          .n_locally_owned_dofs();

      const auto lumped_mass_matrix_inverse_view =
          offline_data_->lumped_mass_matrix_inverse().template view<1>();
      const auto sparsity_simd_view = offline_data_->sparsity_pattern().view();
      const auto cij_matrix_view = offline_data_->cij_matrix().view();

      const auto mach_number =
          hyperbolic_system_->template view<dim, Number>().mach_number();

      /* Enforce the boundary conditions on the momentum of new_U: */
      const auto apply_boundary_conditions = [&]() {
        const auto view = hyperbolic_system_->template view<dim, Number>();

        for (const auto &entry : offline_data_->boundary_map()) {
          // [i, normal, normal_mass, boundary_mass, id, position] = entry
          const auto i = std::get<0>(entry);
          if (i >= n_owned)
            continue;

          const auto normal = std::get<1>(entry);
          const auto id = std::get<4>(entry);
          const auto position = std::get<5>(entry);

          auto U_i = new_U_view.template read_tensor<Number>(i);
          auto M_i = view.momentum(U_i);

          if (id == Boundary::slip) {
            /* Remove normal component of velocity: */
            M_i -= (M_i * normal) * normal;

          } else if (id == Boundary::no_slip) {
            /* Set momentum to zero: */
            M_i = Tensor<1, dim, Number>();

          } else if (id == Boundary::dirichlet) {
            /* Prescribe velocity: */
            M_i = view.momentum(
                initial_values_->initial_state(position, t + tau));
          }

          for (unsigned int d = 0; d < dim; ++d)
            U_i[1 + d] = M_i[d];
          new_U_view.template write_tensor<Number>(U_i, i);
        }
      };

      {
        ComputingTimer::Scope scope(
            "time step [P] 0 - set up stage data and prediction");

        /*
         * ---------------------------------------------------------------------
         * Step 0: Remove the forward Euler prediction of the implicit flux
         * (mass flux and restricted pressure) from the hyperbolic
         * prediction. The hyperbolic update applied it with the explicit
         * weights and the lumped mass matrix, see
         * EulerBarotropicAllMach::HyperbolicDescription. We sweep once over
         * every stage with nonzero explicit weight.
         * ---------------------------------------------------------------------
         */

        for (unsigned int s = 0; s < stage_state_vectors.size(); ++s) {
          const auto w_s = stage_weights_explicit[s];
          if (w_s == Number(0.))
            continue;

          const auto &U_s = stage_state_vectors[s].get();
          const auto U_s_view = U_s.state.template view<problem_dimension>();
          const auto Q_s_view =
              U_s.precomputed.template view<n_precomputed_values>();

          const auto remove_implicit_flux = [&](auto sentinel, unsigned int i) {
            using T = decltype(sentinel);
            const auto view = hyperbolic_system_->template view<dim, T>();
            using precomputed_type = typename decltype(view)::precomputed_type;

            const unsigned int stride_size =
                sparsity_simd_view.stride_of_row(i);
            const unsigned int row_length = sparsity_simd_view.row_length(i);
            if (row_length == 1)
              return;

            const auto m_i = view.momentum(U_s_view.template read_tensor<T>(i));
            const auto p_tilde_i =
                Q_s_view.template read_tensor<T, precomputed_type>(i)[1];

            T F_rho_i = T(0.);
            Tensor<1, dim, T> F_m_i;

            const unsigned int *js = sparsity_simd_view.columns(i);
            for (unsigned int col_idx = 0; col_idx < row_length;
                 ++col_idx, js += stride_size) {
              const auto c_ij =
                  cij_matrix_view.template read_tensor<T>(i, col_idx);

              const auto m_j =
                  view.momentum(U_s_view.template read_tensor<T>(js));
              const auto p_tilde_j =
                  Q_s_view.template read_tensor<T, precomputed_type>(js)[1];

              F_rho_i -= (m_i + m_j) * c_ij;
              F_m_i -= (p_tilde_i + p_tilde_j) * c_ij;
            }

            const auto m_i_inv =
                lumped_mass_matrix_inverse_view.template read_entry<T>(i);
            const auto factor = tau * w_s * m_i_inv;

            auto U_i = new_U_view.template read_tensor<T>(i);
            U_i[0] -= factor * F_rho_i;
            for (unsigned int d = 0; d < dim; ++d)
              U_i[1 + d] -= factor * F_m_i[d];
            new_U_view.template write_tensor<T>(U_i, i);
          };

          cpu_simd_loop<Number>("time_step_parabolic_0c",
                                remove_implicit_flux,
                                0,
                                n_internal,
                                n_owned);
        }

        /* The prediction has to satisfy the boundary conditions again: */
        apply_boundary_conditions();
      }

      /*
       * A boolean indicating that a restart is required.
       *
       * In our current implementation we set this boolean to true if the
       * correction produces a negative density.
       *
       * Depending on the chosen "id_violation_strategy" we either signal a
       * restart by throwing a "Restart" object, or we simply increase the
       * number of warnings.
       */
      std::atomic<bool> restart_needed = false;
      /*
       * ---------------------------------------------------------------------
       * Steps 1 and 2: Without an implicit weight of the new stage
       * (w_ll = 0) the elliptic problem reduces to Phi = delta phi. We
       * skip the right hand side and the solve in this case.
       * ---------------------------------------------------------------------
       */
      if (w_ll == Number(0.)) {
        potential_ = delta_phi_;
        affine_constraints_potential_.distribute(potential_);

      } else {
        /*
         * Update MG matrices every 4 solves; this is a balance because more
         * refreshes will render the approximation better, at some additional
         * cost.
         */
        const bool reinitialize_gmg = (cycle_++ % 4 == 0);

        /*
         * Initialize the new potential with the old one:
         */
        potential_ = new_phi;
        {
          ComputingTimer::Scope scope("time step [P] 1 - compute right hand "
                                      "side and update operators.");
          /*
           * ---------------------------------------------------------------------
           * Step 1a: Initialize data vectors.
           * ---------------------------------------------------------------------
           */

          const auto U_w_view = U_w.template view<problem_dimension>();

          const auto initialize = [&](auto sentinel, unsigned int i) {
            using T = decltype(sentinel);
            const auto view = hyperbolic_system_->template view<dim, T>();

            /*
             * We linearize the pressure about the prediction W, which is
             * a second order approximation of the new density. The
             * correction then has to account for the density difference
             * to the prediction without the implicit flux.
             */
            const auto rho_w_i =
                view.density(U_w_view.template read_tensor<T>(i));
            write_entry<T>(rho_w_, rho_w_i, i);

            /* Prediction without the implicit flux: */
            const auto U_tilde_i = new_U_view.template read_tensor<T>(i);
            write_entry<T>(
                temp_dg_, w_ll * (view.density(U_tilde_i) - rho_w_i), i);

            /* The mass flux of the right hand side: */
            const auto M_tilde_i = view.momentum(U_tilde_i);
            for (unsigned int d = 0; d < dim; ++d) {
              const auto delta_m_i = read_entry<T>(delta_m_.block(d), i);
              write_entry<T>(mass_flux_.block(d),
                             tau * w_ll * (w_ll * M_tilde_i[d] + delta_m_i),
                             i);
            }
          };

          cpu_simd_loop<Number>(
              "time_step_parabolic_1a", initialize, 0, n_owned, n_owned);

          offline_data_->affine_constraints().distribute(rho_w_);
          rho_w_.update_ghost_values();

          /*
           * ---------------------------------------------------------------------
           * Step 1b: Project the density onto M_h with the nodal projection
           * and evaluate the full pressure and the rescaled sound speed at
           * the projected density:
           *   phi^w = P(\Pi rho^w),   a = \varepsilon A(\Pi rho^w).
           * The mass term of the right hand side is diagonal in nodal
           * quadrature:
           *   (\varepsilon^2 (w_ll phi^w + delta phi) / a^2, z_i)_h
           *     = m_i \varepsilon^2 (w_ll phi^w_i + delta phi_i) / a_i^2.
           * potential_rhs_ temporarily holds the projected density.
           * ---------------------------------------------------------------------
           */

          nodal_projection(potential_rhs_, rho_w_);
          affine_constraints_potential_.distribute(potential_rhs_);

          const auto &lumped_mass = elliptic_operator_.lumped_mass();
          const auto evaluate_eos = [&](auto sentinel, unsigned int i) {
            using T = decltype(sentinel);
            const auto view = hyperbolic_system_->template view<dim, T>();

            const auto rho_i = read_entry<T>(potential_rhs_, i);
            const auto phi_w_i = view.full_pressure(rho_i);
            const auto a_i = mach_number * view.full_speed_of_sound(rho_i);
            write_entry<T>(rescaled_sound_speed_cg_, a_i, i);

            const auto m_i = read_entry<T>(lumped_mass, i);
            const auto delta_phi_i = read_entry<T>(delta_phi_, i);
            write_entry<T>(potential_rhs_,
                           m_i * mach_number * mach_number *
                               (w_ll * phi_w_i + delta_phi_i) / (a_i * a_i),
                           i);
          };

          cpu_simd_loop<Number>("time_step_parabolic_1b",
                                evaluate_eos,
                                0,
                                n_owned_cg,
                                n_owned_cg);

          affine_constraints_potential_.distribute(rescaled_sound_speed_cg_);
          rescaled_sound_speed_cg_.update_ghost_values();
          potential_rhs_.zero_out_ghost_values();

          /*
           * ---------------------------------------------------------------------
           * Step 1c: Add the mass flux and the density difference
           * w_ll (rho~^w - rho^w, z)_h to the right hand side, with the
           * nodal quadrature that the density correction in Step 4 uses.
           * ---------------------------------------------------------------------
           */

          mass_flux_.update_ghost_values();
          weak_divergence(potential_rhs_, mass_flux_, /* zero dst */ false);

          offline_data_->affine_constraints().distribute(temp_dg_);
          nodal_product(potential_rhs_, temp_dg_);

          /*
           * ---------------------------------------------------------------------
           * Step 1d: Reinitialize elliptic operator.
           * ---------------------------------------------------------------------
           */

          elliptic_operator_.set_data(rescaled_sound_speed_cg_,
                                      (tau * w_ll) * (tau * w_ll));

          if (reinitialize_gmg)
            multigrid_preconditioner_.update_smoother(*offline_data_,
                                                      multigrid_parameters_,
                                                      rescaled_sound_speed_cg_,
                                                      (tau * w_ll) *
                                                          (tau * w_ll));

          /*
           * The sound speed is an input of matrix free loops; zero out its
           * ghost values so that it is not ghosted when written to again.
           */
          rescaled_sound_speed_cg_.zero_out_ghost_values();
        }

        {
          ComputingTimer::Scope scope(
              "time step [P] 3 - solve poisson problem");

          affine_constraints_potential_.set_zero(potential_);
          affine_constraints_potential_.set_zero(potential_rhs_);

          /*
           * ---------------------------------------------------------------------
           * Step 2: Solve the elliptic equation
           *   (eps^2 Phi / a^2, z)_h + (tau w_ll)^2 L_h(Phi, z) = F(z).
           * ---------------------------------------------------------------------
           */
          const auto tolerance =
              (tolerance_linfty_norm_ ? potential_rhs_.linfty_norm()
                                      : potential_rhs_.l2_norm()) *
              tolerance_;

          try {
            if (!use_gmg_)
              throw SolverControl::NoConvergence(0, 0.);

            SolverControl gmg_solver_control(gmg_max_iter_, tolerance);
            SolverCG<ScalarHostVector<Number>> solver(gmg_solver_control);

            solver.solve(elliptic_operator_,
                         potential_,
                         potential_rhs_,
                         multigrid_preconditioner_);

            /* update exponential moving average */
            n_iterations_step_ =
                0.9 * n_iterations_step_ + 0.1 * gmg_solver_control.last_step();

          } catch (SolverControl::NoConvergence &) {

            elliptic_operator_.compute_diagonal(diagonal_preconditioner_);
            SolverControl solver_control(elliptic_operator_.m(), tolerance);

            SolverCG<ScalarHostVector<Number>> solver(solver_control);

            solver.solve(elliptic_operator_,
                         potential_,
                         potential_rhs_,
                         diagonal_preconditioner_);


            /* update exponential moving average */
            n_iterations_step_ *= 0.9;
            n_iterations_step_ += 0.1 * (use_gmg_ ? gmg_max_iter_ : 0) +
                                  0.1 * solver_control.last_step();
          }
          affine_constraints_potential_.distribute(potential_);
        }
      }

      {
        ComputingTimer::Scope scope("time step [P] 4 - compute new momentum");

        /*
         * ---------------------------------------------------------------------
         * Step 3a: Compute the right hand side for the momentum update,
         * (-\nabla Phi, \chi_i). mass_flux_ is not needed until Step 4a
         * and holds the result.
         * ---------------------------------------------------------------------
         */

        auto &grad_potential = mass_flux_;
        grad_potential.zero_out_ghost_values();

        matrix_free_.template cell_loop<BlockHostVector,
                                        ScalarHostVector<Number>>(
            [&](const auto &data,
                auto &dst,
                const auto &src,
                const auto cell_range) {
              FEEvaluation<dim, order_fe, order_quad, 1, Number> fee_potential(
                  data, /*cg*/ 0, /*full*/ 0);
              FEEvaluation<dim, order_fe_hyp, order_quad, dim, Number> fee_test(
                  data, /*hyp*/ 1, /*full*/ 0);

              for (unsigned int cell = cell_range.first;
                   cell < cell_range.second;
                   ++cell) {
                fee_potential.reinit(cell);
                fee_test.reinit(cell);

                fee_potential.gather_evaluate(src, EvaluationFlags::gradients);
                for (unsigned int q = 0; q < fee_test.n_q_points; ++q) {
                  fee_test.submit_value(-fee_potential.get_gradient(q), q);
                }

                fee_test.integrate_scatter(EvaluationFlags::values, dst);
              }
            },
            grad_potential,
            potential_,
            /* zero destination */ true);

        /*
         * ---------------------------------------------------------------------
         * Step 3b: compute new momentum and enforce boundary conditions. If
         * the ansatz is dg the momentum update is a full cell mass matrix
         * update.
         * ---------------------------------------------------------------------
         */

        const auto momentum_update = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);

          const unsigned int row_length = sparsity_simd_view.row_length(i);
          if (row_length == 1)
            return;

          const auto m_i_inv =
              lumped_mass_matrix_inverse_view.template read_entry<T>(i);
          const auto factor = tau * m_i_inv;

          auto U_i = new_U_view.template read_tensor<T>(i);
          for (unsigned int d = 0; d < dim; ++d)
            U_i[1 + d] += factor * read_entry<T>(grad_potential.block(d), i);
          new_U_view.template write_tensor<T>(U_i, i);
        };

        cpu_simd_loop<Number>(
            "time_step_parabolic_4a", momentum_update, 0, n_internal, n_owned);

        apply_boundary_conditions();
      }

      {
        ComputingTimer::Scope scope(
            "time step [P] 5 - compute new densities and phi");
        /*
         * ---------------------------------------------------------------------
         * Step 4a: Compute the density correction R in the continuous
         * space of the potential,
         *   m^M_k R_k = tau (q, grad z_k) - tau <q . n, z_k>,
         *   q = w_ll m^{n,l} + delta m,
         * with exactly integrated products, as in the right hand side of
         * the elliptic problem. This way the density correction is exactly
         * the one that the elliptic problem accounts for. potential_rhs_
         * is not needed after the solve and holds R.
         * ---------------------------------------------------------------------
         */

        const auto compute_mass_flux = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);
          const auto view = hyperbolic_system_->template view<dim, T>();
          const auto m_new_i =
              view.momentum(new_U_view.template read_tensor<T>(i));
          for (unsigned int d = 0; d < dim; ++d) {
            const auto delta_m_i = read_entry<T>(delta_m_.block(d), i);
            write_entry<T>(
                mass_flux_.block(d), w_ll * m_new_i[d] + delta_m_i, i);
          }
        };

        cpu_simd_loop<Number>(
            "time_step_parabolic_5a", compute_mass_flux, 0, n_owned, n_owned);

        mass_flux_.update_ghost_values();

        auto &density_correction = potential_rhs_;
        weak_divergence(density_correction, mass_flux_, /* zero dst */ true);
        divide_by_lumped_mass(density_correction, tau);

        /*
         * Evaluate R at the nodes of the hyperbolic ansatz space. For a cG
         * ansatz the two spaces coincide and R_h(x_i) = R_i; for a dG
         * ansatz we interpolate R into temp_dg_:
         */
        affine_constraints_potential_.distribute(density_correction);
        density_correction.update_ghost_values();

        if (offline_data_->have_discontinuous_ansatz())
          nodal_interpolation(temp_dg_, density_correction);
        const auto &density_correction_h =
            offline_data_->have_discontinuous_ansatz() ? temp_dg_
                                                       : density_correction;

        /*
         * ---------------------------------------------------------------------
         * Step 4b: update densities
         * ---------------------------------------------------------------------
         */

        const auto update_density = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);

          const auto row_length = sparsity_simd_view.row_length(i);
          if (row_length == 1)
            return;

          auto U_i = new_U_view.template read_tensor<T>(i);
          const auto new_rho_i =
              U_i[0] + read_entry<T>(density_correction_h, i);

          /*
           * Signal a restart if the new density is not strictly positive
           * (or not a number) in any SIMD lane:
           */
          constexpr auto gt = dealii::SIMDComparison::greater_than;
          const auto violation = ryujin::compare_and_apply_mask<gt>(
              new_rho_i, T(0.), T(0.), T(1.));
          if (!(T(0.) == violation)) {
#ifdef DEBUG_OUTPUT
            std::cout << "Negative density!\n"
                      << "i = " << i << "rho_i_new = " << new_rho_i << "\n";
#endif
            restart_needed = true;
          }

          U_i[0] = new_rho_i;
          new_U_view.template write_tensor<T>(U_i, i);
        };

        cpu_simd_loop<Number>(
            "time_step_parabolic_5b", update_density, 0, n_internal, n_owned);

        density_correction.zero_out_ghost_values();
      }

      if (graph_viscosity_scaling_ != 0.) {
        ComputingTimer::Scope scope("time step [P] 6 - graph viscosity");

        /*
         * ---------------------------------------------------------------------
         * Step 4c: Explicit graph viscosity substep on the corrected state
         * Ũ, see @cite ryujin-2026-9, Definition 4.2:
         *
         *   U_i <- Ũ_i + (tau/m_i) Σ_{j≠i} d^P_ij (Ũ_j - Ũ_i),
         *
         *   d^P_ij = s (lambda_ij - lambdã_ij) |c_ij|
         *            max(0, 1 - max(C_i, C_j)) max(alpha_i, alpha_j),
         *   C_i    = (tau/m_i) Σ_{j≠i} lambda_ij |c_ij|,
         *
         * where lambda_ij and lambdã_ij are the maximal full and restricted
         * wave speeds |u·n_ij| + A and |u·n_ij| + ã at U^n. The viscosity
         * restores the full-speed viscosity missing in the prediction for
         * an acoustic CFL number C below one and vanishes for C >= 1.
         * Since tau Σ_j d^P_ij / m_i <= C_i (1 - C_i) <= 1/4 for a scaling
         * factor s in [0, 1] the update is a convex combination of Ũ over
         * the stencil.
         *
         * The oscillation indicator alpha_i is computed from the momentum
         * m̃ of Ũ: with the averaged differences
         *
         *   D2_i = mean_{j≠i} (m̃_j - m̃_i),  D1_i = mean_{j≠i} |m̃_j - m̃_i|,
         *
         * we set, as a maximum over the components,
         *
         *   beta_i  = min(1, |D2_i - minmod_k D2_k| / D1_i),
         *   alpha_i = max(0, beta_i - alpha_0) / (1 - alpha_0),
         *
         * where the minmod is taken over the stencil of the stencil of i.
         * The indicator is one at an extremum of a grid scale oscillation
         * and small for smooth data, also at a smooth extremum. The
         * threshold alpha_0 switches the viscosity off there: at a smooth
         * extremum numerator and denominator of beta_i are both small and
         * without the threshold perturbations of the momentum feed back
         * into the viscosity.
         * The density does not enter: at low Mach numbers an indicator of
         * the density is dominated by grid scale noise.
         * ---------------------------------------------------------------------
         */

        auto &D2 = mean_difference_;
        auto &D1 = mean_abs_difference_;
        auto &D2_min = mean_difference_min_;
        auto &D2_max = mean_difference_max_;

        new_U_view.update_ghost_values();

        /*
         * The restricted sound speed ã and the full sound speed A at U^n
         * are precomputed values of the old state, see
         * HyperbolicSystem::fill_precomputed_values():
         */
        const auto &U_n = stage_state_vectors[0].get();
        const auto U_n_view = U_n.state.template view<problem_dimension>();
        const auto Q_n_view =
            U_n.precomputed.template view<n_precomputed_values>();
        const auto &A_n = U_n.dynamic_precomputed[1].deal_ii_vector();

        /*
         * The maximal full and restricted wave speed lambda_ij and
         * lambdã_ij, and |c_ij|:
         */
        const auto wave_speeds = [&](const auto &view,
                                     const auto &U_n_i,
                                     const unsigned int i,
                                     const auto *js,
                                     const unsigned int col_idx) {
          using T = std::remove_cvref_t<decltype(view.density(U_n_i))>;
          using View = std::remove_cvref_t<decltype(view)>;
          using precomputed_type = typename View::precomputed_type;

          const auto U_n_j = U_n_view.template read_tensor<T>(js);
          const auto a_tilde_i =
              Q_n_view.template read_tensor<T, precomputed_type>(i)[2];
          const auto a_tilde_j =
              Q_n_view.template read_tensor<T, precomputed_type>(js)[2];
          const auto c_ij = cij_matrix_view.template read_tensor<T>(i, col_idx);
          const auto norm = c_ij.norm();

          const auto u_i = std::abs(view.momentum(U_n_i) * c_ij) /
                           (view.density(U_n_i) * norm);
          const auto u_j = std::abs(view.momentum(U_n_j) * c_ij) /
                           (view.density(U_n_j) * norm);

          const auto lambda = std::max(u_i + read_entry<T>(A_n, i),
                                       u_j + read_entry<T>(A_n, js));
          const auto lambda_tilde = std::max(u_i + a_tilde_i, u_j + a_tilde_j);

          return std::make_tuple(lambda, lambda_tilde, norm);
        };

        /* The acoustic CFL number C_i and the differences D2_i and D1_i: */
        const auto compute_cfl = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);
          const auto view = hyperbolic_system_->template view<dim, T>();

          const unsigned int stride_size = sparsity_simd_view.stride_of_row(i);
          const unsigned int row_length = sparsity_simd_view.row_length(i);
          if (row_length == 1) {
            write_entry<T>(acoustic_cfl_, T(0.), i);
            return;
          }

          const auto U_n_i = U_n_view.template read_tensor<T>(i);
          const auto m_i = view.momentum(new_U_view.template read_tensor<T>(i));

          T sum = T(0.);
          Tensor<1, dim, T> d2_i, d1_i;
          const unsigned int *js = sparsity_simd_view.columns(i) + stride_size;
          for (unsigned int col_idx = 1; col_idx < row_length;
               ++col_idx, js += stride_size) {
            const auto [lambda, lambda_tilde, norm] =
                wave_speeds(view, U_n_i, i, js, col_idx);
            sum += lambda * norm;

            const auto m_j =
                view.momentum(new_U_view.template read_tensor<T>(js));
            for (unsigned int d = 0; d < dim; ++d) {
              d2_i[d] += m_j[d] - m_i[d];
              d1_i[d] += std::abs(m_j[d] - m_i[d]);
            }
          }

          const auto m_i_inv =
              lumped_mass_matrix_inverse_view.template read_entry<T>(i);
          write_entry<T>(acoustic_cfl_, tau * m_i_inv * sum, i);

          const auto factor = T(Number(1.) / Number(row_length - 1));
          for (unsigned int d = 0; d < dim; ++d) {
            write_entry<T>(D2.block(d), factor * d2_i[d], i);
            write_entry<T>(D1.block(d), factor * d1_i[d], i);
          }
        };

        cpu_simd_loop<Number>(
            "time_step_parabolic_6b", compute_cfl, 0, n_internal, n_owned);

        acoustic_cfl_.update_ghost_values();
        D2.update_ghost_values();

        /*
         * Minimum and maximum over the stencil of the vectors lower and
         * upper:
         */
        const auto stencil_bounds = [&](auto sentinel,
                                        const unsigned int i,
                                        const BlockHostVector &lower,
                                        const BlockHostVector &upper) {
          using T = decltype(sentinel);

          const unsigned int stride_size = sparsity_simd_view.stride_of_row(i);
          const unsigned int row_length = sparsity_simd_view.row_length(i);

          Tensor<1, dim, T> min, max;
          for (unsigned int d = 0; d < dim; ++d) {
            min[d] = read_entry<T>(lower.block(d), i);
            max[d] = read_entry<T>(upper.block(d), i);
          }

          const unsigned int *js = sparsity_simd_view.columns(i) + stride_size;
          for (unsigned int col_idx = 1; col_idx < row_length;
               ++col_idx, js += stride_size) {
            for (unsigned int d = 0; d < dim; ++d) {
              min[d] = std::min(min[d], read_entry<T>(lower.block(d), js));
              max[d] = std::max(max[d], read_entry<T>(upper.block(d), js));
            }
          }

          return std::make_pair(min, max);
        };

        const auto compute_bounds = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);

          if (sparsity_simd_view.row_length(i) == 1)
            return;

          const auto [min, max] = stencil_bounds(sentinel, i, D2, D2);
          for (unsigned int d = 0; d < dim; ++d) {
            write_entry<T>(D2_min.block(d), min[d], i);
            write_entry<T>(D2_max.block(d), max[d], i);
          }
        };

        cpu_simd_loop<Number>(
            "time_step_parabolic_6c", compute_bounds, 0, n_internal, n_owned);

        D2_min.update_ghost_values();
        D2_max.update_ghost_values();

        const auto compute_alpha = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);

          if (sparsity_simd_view.row_length(i) == 1) {
            write_entry<T>(alpha_, T(0.), i);
            return;
          }

          const auto [min, max] = stencil_bounds(sentinel, i, D2_min, D2_max);
          const auto alpha_0 = T(graph_viscosity_threshold_);

          T alpha_i = T(0.);
          for (unsigned int d = 0; d < dim; ++d) {
            const auto minmod =
                std::max(T(0.), min[d]) - std::max(T(0.), -max[d]);
            const auto numerator =
                std::abs(read_entry<T>(D2.block(d), i) - minmod);
            alpha_i = std::max(
                alpha_i,
                safe_division(numerator, read_entry<T>(D1.block(d), i)));
          }
          alpha_i = std::max(T(0.), std::min(T(1.), alpha_i) - alpha_0) /
                    (T(1.) - alpha_0);
          write_entry<T>(alpha_, alpha_i, i);
        };

        cpu_simd_loop<Number>(
            "time_step_parabolic_6d", compute_alpha, 0, n_internal, n_owned);

        alpha_.update_ghost_values();

        /*
         * Viscous increments of density (temp_dg_) and momentum
         * (mass_flux_):
         */
        const auto compute_viscosity = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);
          const auto view = hyperbolic_system_->template view<dim, T>();

          const unsigned int stride_size = sparsity_simd_view.stride_of_row(i);
          const unsigned int row_length = sparsity_simd_view.row_length(i);
          if (row_length == 1)
            return;

          const auto U_n_i = U_n_view.template read_tensor<T>(i);
          const auto U_i = new_U_view.template read_tensor<T>(i);
          const auto C_i = read_entry<T>(acoustic_cfl_, i);
          const auto alpha_i = read_entry<T>(alpha_, i);
          const auto scaling = T(graph_viscosity_scaling_);

          Tensor<1, problem_dimension, T> V_i;
          const unsigned int *js = sparsity_simd_view.columns(i) + stride_size;
          for (unsigned int col_idx = 1; col_idx < row_length;
               ++col_idx, js += stride_size) {
            const auto [lambda, lambda_tilde, norm] =
                wave_speeds(view, U_n_i, i, js, col_idx);

            const auto U_j = new_U_view.template read_tensor<T>(js);
            const auto C_j = read_entry<T>(acoustic_cfl_, js);
            const auto alpha_j = read_entry<T>(alpha_, js);

            const auto d_ij = scaling * std::max(T(0.), lambda - lambda_tilde) *
                              norm *
                              std::max(T(0.), T(1.) - std::max(C_i, C_j)) *
                              std::max(alpha_i, alpha_j);

            V_i += d_ij * (U_j - U_i);
          }

          const auto m_i_inv =
              lumped_mass_matrix_inverse_view.template read_entry<T>(i);
          write_entry<T>(temp_dg_, tau * m_i_inv * V_i[0], i);
          for (unsigned int d = 0; d < dim; ++d)
            write_entry<T>(mass_flux_.block(d), tau * m_i_inv * V_i[1 + d], i);
        };

        cpu_simd_loop<Number>("time_step_parabolic_6e",
                              compute_viscosity,
                              0,
                              n_internal,
                              n_owned);

        const auto apply_viscosity = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);

          if (sparsity_simd_view.row_length(i) == 1)
            return;

          auto U_i = new_U_view.template read_tensor<T>(i);
          U_i[0] += read_entry<T>(temp_dg_, i);
          for (unsigned int d = 0; d < dim; ++d)
            U_i[1 + d] += read_entry<T>(mass_flux_.block(d), i);
          new_U_view.template write_tensor<T>(U_i, i);
        };

        cpu_simd_loop<Number>(
            "time_step_parabolic_6f", apply_viscosity, 0, n_internal, n_owned);

        /* The viscous state has to satisfy the boundary conditions again: */
        apply_boundary_conditions();
      }

      {
        /*
         * ---------------------------------------------------------------------
         * Step 4d: Update phi.
         * ---------------------------------------------------------------------
         */

        const auto compute_phi = [&](auto sentinel, unsigned int i) {
          using T = decltype(sentinel);

          const auto Phi_i = read_entry<T>(potential_, i);
          const auto delta_phi_i = read_entry<T>(delta_phi_, i);
          write_entry<T>(new_phi,
                         (w_ll == Number(0.)) ? Phi_i
                                              : (Phi_i - delta_phi_i) / w_ll,
                         i);
        };

        cpu_simd_loop<Number>(
            "time_step_parabolic_5c", compute_phi, 0, n_owned_cg, n_owned_cg);

        new_U_view.update_ghost_values();
        new_phi.update_ghost_values();
      }

      {
        ComputingTimer::Scope scope(
            "time step [X] _ - synchronization barriers");

        /*
         * Synchronize whether we have to restart or correct the time step.
         * Even though the restart/correction condition itself only affects
         * the local ensemble we nevertheless need to synchronize the
         * boolean in case we perform synchronized global time steps.
         * (Otherwise different ensembles might end up with a different
         * time step.)
         */

        restart_needed.store(Utilities::MPI::logical_or(
            restart_needed.load(),
            mpi_ensemble_.synchronization_communicator()));
      }

      if (restart_needed) {
        switch (this->id_violation_strategy_) {
        case IDViolationStrategy::warn:
          this->n_warnings_++;
          break;
        case IDViolationStrategy::raise_exception:
          this->n_restarts_++;
          /* Half step size is a good heuristic: */
          throw Restart{Number(0.5) * tau};
        }
      }
    }


    template <int dim, typename Number>
    void ParabolicModule<dim, Number>::print_solver_statistics(
        std::ostream &output) const
    {
      output << "        [ " << std::setprecision(2) << std::fixed
             << n_iterations_step_ << (use_gmg_ ? " GMG pot ]" : " CG pot ]")
             << std::endl;
    }
  } // namespace EulerBarotropicAllMach
} // namespace ryujin
