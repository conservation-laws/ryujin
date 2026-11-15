//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2025 - 2026 by the ryujin authors
//

#pragma once

#include <deal.II/base/types.h>
#include <deal.II/matrix_free/evaluation_flags.h>
#include <limits>
#include <ryujin/base/loop.h>
#include <ryujin/base/observer_pointer.h>
#include <ryujin/base/simd.h>
#include <ryujin/discretization/offline_data.h>

#include <deal.II/base/vectorization.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/multigrid/mg_base.h>
#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/mg_smoother.h>
#include <deal.II/multigrid/mg_transfer_matrix_free.h>
#include <deal.II/multigrid/multigrid.h>

namespace ryujin
{
  namespace EulerBarotropicAllMach
  {
#ifndef DOXYGEN
    template <typename T, typename... Args>
    void create(std::unique_ptr<T> &ptr, Args &&...args)
    {
      ptr = std::make_unique<T>(args...);
    }
#endif


    /**
     * A matrix-free operator that implements the action of the elliptic
     * operator of the correction step, see @cite ryujin-2026-9, Eq. (4.9),
     * \f[
     *   a_h(\Phi_h, z_h) = (\varepsilon^2 \Phi_h / a^2, z_h)_h
     *                      + (\tau_l w_{l,l})^2 \mathcal L_h(\Phi_h, z_h),
     * \f]
     * with the Laplacian in Darcy form
     * \f[
     *   \mathcal L_h(\Phi_h, z_h) = \sum_i \frac{1}{m_i}
     *   (\nabla\Phi_h, \chi_i) \cdot (\nabla z_h, \chi_i),
     * \f]
     * where \f$\chi_i\f$ are the basis functions of the hyperbolic ansatz
     * space and \f$m_i = (\chi_i, 1)\f$ is their lumped mass. The lumped
     * mass is integrated exactly, as the lumped mass matrix of the
     * hyperbolic update that the momentum correction uses.
     *
     * For a dG ansatz every \f$\chi_i\f$ is supported on a single cell
     * and the form is assembled cell by cell. For a cG ansatz the support
     * spans several cells: the products \f$(\nabla\Phi_h, \chi_i)\f$ are
     * summed over the support before the division by \f$m_i\f$, see
     * initialize(). The diagonal (and the operator on multigrid levels)
     * always use the cellwise form, which for a cG ansatz is a spectrally
     * equivalent approximation.
     *
     * @ingroup EulerBarotropicAllMachEquations
     */
    template <int dim, typename Number>
    class EllipticOperator : public dealii::EnableObserverPointer
    {
    public:
      // FIXME: refactor
      static constexpr unsigned int order_fe = 1;
      static constexpr unsigned int order_fe_hyp = 1;
      static constexpr unsigned int order_quad = order_fe_hyp + 1;

      using ScalarVector = ScalarHostVector<Number>;
      using BlockVector =
          dealii::LinearAlgebra::distributed::BlockVector<Number>;

      EllipticOperator() = default;

      /**
       * Initialize the operator. If @p across_cells is set the Darcy form
       * is assembled over the full support of the basis functions of the
       * hyperbolic ansatz space, which is necessary for a cG ansatz.
       */
      void initialize(const dealii::MatrixFree<dim, Number> &matrix_free,
                      const Number mach_number,
                      const bool across_cells = false)
      {
        matrix_free_ = &matrix_free;
        mach_number_ = mach_number;
        across_cells_ = across_cells;

        /*
         * The diagonal of the operator is
         *   (\tau_l w_{l,l})^2 L_i + \varepsilon^2 m^M_i / a_i^2,
         * where L_i is the diagonal of the cellwise Darcy form and m^M_i
         * the lumped mass of the continuous space. Both only depend on the
         * mesh:
         */
        matrix_free.initialize_dof_vector(laplace_diagonal_, /*cg*/ 0);
        matrix_free.initialize_dof_vector(lumped_mass_, /*cg*/ 0);
        {
          FEEvaluationCG fee(matrix_free, /*cg*/ 0, /*full*/ 0);
          FEEvaluationCG fee_mass(matrix_free, /*cg*/ 0, /*nodal*/ 1);
          FEEvaluationVectorDG fee_dg(matrix_free, /*hyp*/ 1, /*full*/ 0);
          FEEvaluationDG fee_lumped_mass(matrix_free, /*hyp*/ 1, /*full*/ 0);

          dealii::AlignedVector<VA> diagonal(fee.dofs_per_cell);

          for (unsigned int cell = 0; cell < matrix_free.n_cell_batches();
               ++cell) {
            fee.reinit(cell);
            fee_mass.reinit(cell);
            fee_dg.reinit(cell);
            fee_lumped_mass.reinit(cell);
            compute_lumped_mass(fee_lumped_mass);

            for (unsigned int q = 0; q < fee_mass.n_q_points; ++q)
              fee_mass.submit_value(VA(1.), q);
            fee_mass.integrate(dealii::EvaluationFlags::values);
            fee_mass.distribute_local_to_global(lumped_mass_);

            /*
             * Apply the Darcy form to every shape function z_i of K and
             * keep the diagonal entry:
             */
            for (unsigned int i = 0; i < fee.dofs_per_cell; ++i) {
              for (unsigned int j = 0; j < fee.dofs_per_cell; ++j)
                fee.begin_dof_values()[j] = VA(0.);
              fee.begin_dof_values()[i] = VA(1.);

              fee.evaluate(dealii::EvaluationFlags::gradients);
              apply_darcy_form(fee, fee_dg, fee_lumped_mass, Number(1.));
              fee.integrate(dealii::EvaluationFlags::gradients);
              diagonal[i] = fee.begin_dof_values()[i];
            }

            for (unsigned int i = 0; i < fee.dofs_per_cell; ++i)
              fee.begin_dof_values()[i] = diagonal[i];
            fee.distribute_local_to_global(laplace_diagonal_);
          }
          laplace_diagonal_.compress(dealii::VectorOperation::add);
          lumped_mass_.compress(dealii::VectorOperation::add);
        }

        if (!across_cells_)
          return;

        /*
         * The inverse lumped masses 1/m_i of the hyperbolic ansatz space
         * (zero for constrained degrees of freedom) and storage for the
         * lifted gradient:
         */

        matrix_free.initialize_dof_vector(lumped_mass_inverse_, /*hyp*/ 1);
        lifted_gradient_.reinit(dim);
        for (unsigned int d = 0; d < dim; ++d)
          matrix_free.initialize_dof_vector(lifted_gradient_.block(d), 1);

        FEEvaluationDG fee_lumped_mass(matrix_free, /*hyp*/ 1, /*full*/ 0);
        for (unsigned int cell = 0; cell < matrix_free.n_cell_batches();
             ++cell) {
          fee_lumped_mass.reinit(cell);
          compute_lumped_mass(fee_lumped_mass);
          fee_lumped_mass.distribute_local_to_global(lumped_mass_inverse_);
        }
        lumped_mass_inverse_.compress(dealii::VectorOperation::add);

        for (auto &m_i : lumped_mass_inverse_)
          m_i = (m_i == Number(0.)) ? Number(0.) : Number(1.) / m_i;
      }


      dealii::types::global_dof_index m() const
      {
        return matrix_free_->get_vector_partitioner(0)->size();
      }


      Number el(const unsigned int, const unsigned int) const
      {
        Assert(false, dealii::ExcNotImplemented());
        return Number();
      }


      /**
       * Return the lumped masses \f$m^M_k = (1, z_k)_h\f$ of the
       * continuous space of the potential (zero for constrained degrees of
       * freedom).
       */
      const ScalarVector &lumped_mass() const
      {
        return lumped_mass_;
      }


      /**
       * Set the rescaled sound speed @p sound_speed_cg in the continuous
       * space of the potential and the factor @p time_factor
       * \f$=(\tau_l w_{l,l})^2\f$ of the Laplacian.
       */
      void set_data(ScalarVector &sound_speed_cg, Number time_factor) const
      {
        sound_speed_cg_ = &sound_speed_cg;
        time_factor_ = time_factor;
      }


      void vmult(ScalarVector &dst, const ScalarVector &src) const
      {
        Assert(dst.get_partitioner() == src.get_partitioner(),
               dealii::ExcMessage("src and dst have 2 different partitioners"));

        using namespace dealii;

        if (across_cells_) {
          /*
           * Lift the gradient into the hyperbolic ansatz space,
           *   g_i = (\nabla\Phi_h, \chi_i) / m_i,
           * with the products summed over the support of \chi_i:
           */
          matrix_free_->template cell_loop<BlockVector, ScalarVector>(
              [&](const auto &data,
                  auto &dst,
                  const auto &src,
                  const auto range) {
                FEEvaluationCG fee(data, /*cg*/ 0, /*full*/ 0);
                FEEvaluationVectorDG fee_dg(data, /*hyp*/ 1, /*full*/ 0);
                for (unsigned int cell = range.first; cell < range.second;
                     ++cell) {
                  fee.reinit(cell);
                  fee_dg.reinit(cell);
                  fee.gather_evaluate(src, EvaluationFlags::gradients);
                  for (unsigned int q = 0; q < fee.n_q_points; ++q)
                    fee_dg.submit_value(to_value(fee.get_gradient(q)), q);
                  fee_dg.integrate_scatter(EvaluationFlags::values, dst);
                }
              },
              lifted_gradient_,
              src,
              /*zero destination*/ true);

          const unsigned int n_owned =
              lumped_mass_inverse_.get_partitioner()->locally_owned_size();
          const auto scale = [&](auto sentinel, const unsigned int i) {
            using T = decltype(sentinel);
            const auto m_i_inv = read_entry<T>(lumped_mass_inverse_, i);
            for (unsigned int d = 0; d < dim; ++d) {
              auto &g = lifted_gradient_.block(d);
              write_entry<T>(g, m_i_inv * read_entry<T>(g, i), i);
            }
          };
          cpu_simd_loop<Number>("", scale, 0, n_owned, n_owned);

          lifted_gradient_.update_ghost_values();
        }

        sound_speed_cg_->update_ghost_values();

        const auto elliptic_operator = [&](const auto &data,
                                           auto &dst,
                                           const auto &src,
                                           const auto range) {
          /*
           * fee:             \Phi_h, gradients in Gauss quadrature,
           * fee_mass:        \Phi_h, values in nodal quadrature,
           * fee_sound_speed: a, values in nodal quadrature,
           * fee_dg:          the lifted gradient g_h,
           * fee_lumped_mass: the cellwise lumped masses of the dg space.
           */
          FEEvaluationCG fee(data, /*cg*/ 0, /*full*/ 0);
          FEEvaluationCG fee_mass(data, /*cg*/ 0, /*nodal*/ 1);
          FEEvaluationCG fee_sound_speed(data, /*cg*/ 0, /*nodal*/ 1);
          FEEvaluationVectorDG fee_dg(data, /*hyp*/ 1, /*full*/ 0);
          FEEvaluationDG fee_lumped_mass(data, /*hyp*/ 1, /*full*/ 0);

          for (unsigned int cell = range.first; cell < range.second; ++cell) {
            fee.reinit(cell);
            fee_mass.reinit(cell);
            fee_sound_speed.reinit(cell);
            fee_dg.reinit(cell);

            /* The Laplacian, (\tau_l w_{l,l})^2 L_h(\Phi_h, z_h) on K: */
            if (across_cells_) {
              fee_dg.gather_evaluate(lifted_gradient_, EvaluationFlags::values);
              for (unsigned int q = 0; q < fee.n_q_points; ++q)
                fee.submit_gradient(
                    time_factor_ * to_gradient(fee_dg.get_value(q)), q);
            } else {
              fee_lumped_mass.reinit(cell);
              compute_lumped_mass(fee_lumped_mass);
              fee.gather_evaluate(src, EvaluationFlags::gradients);
              apply_darcy_form(fee, fee_dg, fee_lumped_mass, time_factor_);
            }

            /* The mass term, (\varepsilon^2 \Phi_h / a^2, z_h)_h on K: */
            fee_mass.gather_evaluate(src, EvaluationFlags::values);
            fee_sound_speed.gather_evaluate(*sound_speed_cg_,
                                            EvaluationFlags::values);
            for (unsigned int q = 0; q < fee_mass.n_q_points; ++q) {
              const auto a = fee_sound_speed.get_value(q);
              fee_mass.submit_value(mach_number_ * mach_number_ *
                                        fee_mass.get_value(q) / (a * a),
                                    q);
            }

            fee.integrate_scatter(EvaluationFlags::gradients, dst);
            fee_mass.integrate_scatter(EvaluationFlags::values, dst);
          }
        };

        matrix_free_->template cell_loop<ScalarVector, ScalarVector>(
            elliptic_operator, dst, src, /*zero destination*/ true);

        sound_speed_cg_->zero_out_ghost_values();
        if (across_cells_)
          lifted_gradient_.zero_out_ghost_values();
      }


      void Tvmult(ScalarVector &dst, const ScalarVector &src) const
      {
        vmult(dst, src);
      }


      /**
       * Compute the inverse of the diagonal of the operator with the
       * cellwise Darcy form. For hanging nodes the diagonal of the mass
       * term is approximated by \f$\varepsilon^2 m^M_i / a_i^2\f$.
       */
      void compute_diagonal(
          dealii::DiagonalMatrix<ScalarVector> &diagonal_matrix) const
      {
        ScalarVector &diagonal_vector = diagonal_matrix.get_vector();
        const auto &partitioner = matrix_free_->get_vector_partitioner(0);
        if (diagonal_vector.get_partitioner() != partitioner)
          diagonal_vector.reinit(partitioner);

        const unsigned int n_owned = partitioner->locally_owned_size();

        /*
         * Constrained degrees of freedom have a zero diagonal entry, set
         * it to one:
         */
        const auto body = [&](auto sentinel, const unsigned int i) {
          using T = decltype(sentinel);
          const auto L_i = read_entry<T>(laplace_diagonal_, i);
          const auto m_i = read_entry<T>(lumped_mass_, i);
          const auto a_i = read_entry<T>(*sound_speed_cg_, i);
          const auto d_i = time_factor_ * L_i +
                           mach_number_ * mach_number_ * m_i / (a_i * a_i);
          constexpr auto eq = dealii::SIMDComparison::equal;
          write_entry<T>(diagonal_vector,
                         T(1.) / dealii::compare_and_apply_mask<eq>(
                                     d_i, T(0.), T(1.), d_i),
                         i);
        };
        cpu_simd_loop<Number>("", body, 0, n_owned, n_owned);
      }

    private:
      using FEEvaluationCG =
          dealii::FEEvaluation<dim, order_fe, order_quad, 1, Number>;
      using FEEvaluationDG =
          dealii::FEEvaluation<dim, order_fe_hyp, order_quad, 1, Number>;
      using FEEvaluationVectorDG =
          dealii::FEEvaluation<dim, order_fe_hyp, order_quad, dim, Number>;
      using VA = dealii::VectorizedArray<Number>;

      /*
       * Convert between the gradient of a scalar and the value of a
       * vector valued FEEvaluation (which is a scalar for dim == 1):
       */
      static auto to_value(const dealii::Tensor<1, dim, VA> &gradient)
      {
        if constexpr (dim == 1)
          return gradient[0];
        else
          return gradient;
      }


      template <typename T>
      static dealii::Tensor<1, dim, VA> to_gradient(const T &value)
      {
        if constexpr (dim == 1) {
          dealii::Tensor<1, dim, VA> result;
          result[0] = value;
          return result;
        } else
          return value;
      }


      /**
       * Compute the cellwise lumped masses m_{i,K} = (\chi_i, 1)_K of the
       * hyperbolic ansatz space in Gauss quadrature.
       */
      static void compute_lumped_mass(FEEvaluationDG &fee_lumped_mass)
      {
        for (unsigned int q = 0; q < fee_lumped_mass.n_q_points; ++q)
          fee_lumped_mass.submit_value(VA(1.), q);
        fee_lumped_mass.integrate(dealii::EvaluationFlags::values);
      }


      /**
       * Apply the cellwise Darcy form on the current cell: lift the
       * gradient in @p fee into the hyperbolic ansatz space with the
       * cellwise lumped masses, g_i = (\nabla\Phi_h, \chi_i)_K / m_{i,K},
       * and submit the lifted gradient (times @p factor) for testing
       * with the gradients of the test functions. On return @p fee holds
       * submitted gradients that still have to be integrated.
       */
      static void apply_darcy_form(FEEvaluationCG &fee,
                                   FEEvaluationVectorDG &fee_dg,
                                   const FEEvaluationDG &fee_lumped_mass,
                                   const Number factor)
      {
        using namespace dealii;

        for (unsigned int q = 0; q < fee.n_q_points; ++q)
          fee_dg.submit_value(to_value(fee.get_gradient(q)), q);
        fee_dg.integrate(EvaluationFlags::values);

        const unsigned int n_dofs = fee_lumped_mass.dofs_per_cell;
        for (unsigned int d = 0; d < dim; ++d)
          for (unsigned int i = 0; i < n_dofs; ++i)
            fee_dg.begin_dof_values()[d * n_dofs + i] /=
                fee_lumped_mass.begin_dof_values()[i];

        fee_dg.evaluate(EvaluationFlags::values);
        for (unsigned int q = 0; q < fee.n_q_points; ++q)
          fee.submit_gradient(factor * to_gradient(fee_dg.get_value(q)), q);
      }

      const dealii::MatrixFree<dim, Number> *matrix_free_;
      mutable ScalarVector *sound_speed_cg_;
      mutable Number time_factor_;
      Number mach_number_;
      bool across_cells_ = false;

      ScalarVector laplace_diagonal_;
      ScalarVector lumped_mass_;
      ScalarVector lumped_mass_inverse_;
      mutable BlockVector lifted_gradient_;
    };


    template <int dim, typename Number>
    class MGTransfer : public dealii::MGTransferMatrixFree<dim, Number>
    {
    public:
      void build(const dealii::DoFHandler<dim> &dof_handler,
                 const dealii::MGConstrainedDoFs &mg_constrained_dofs,
                 const dealii::MGLevelObject<dealii::MatrixFree<dim, Number>>
                     &matrix_free)
      {
        dealii::MGTransferMatrixFree<dim, Number>::initialize_constraints(
            mg_constrained_dofs);
        std::vector<std::shared_ptr<const dealii::Utilities::MPI::Partitioner>>
            partitioners(dof_handler.get_triangulation().n_global_levels());
        /* Levels below the minimal level of the hierarchy are not set up: */
        for (unsigned int level = matrix_free.min_level();
             level < partitioners.size();
             ++level)
          partitioners[level] =
              matrix_free[level].get_dof_info(/*cg*/ 0).vector_partitioner;
        dealii::MGTransferMatrixFree<dim, Number>::build(dof_handler,
                                                         partitioners);
      }
    };


    template <int dim, typename Number>
    class MGSmoother : public dealii::EnableObserverPointer
    {
    public:
      // FIXME: refactor
      static constexpr unsigned int order_fe = 1;
      static constexpr unsigned int order_fe_hyp = 1;
      static constexpr unsigned int order_quad = order_fe_hyp + 1;

      using ScalarVector = ScalarHostVector<Number>;
      using ScalarVectorFloat = ScalarHostVector<float>;

      using Preconditioner =
          dealii::PreconditionChebyshev<EllipticOperator<dim, float>,
                                        ScalarVectorFloat>;

      MGSmoother() = default;

      struct MultigridParameters {
        unsigned int gmg_max_iter;
        double gmg_smoother_range;
        double gmg_smoother_max_eig;
        unsigned int gmg_smoother_degree;
        unsigned int gmg_smoother_n_cg_iter;
        unsigned int gmg_min_level;
        double gmg_coarse_tolerance;
      };

      void initialize(const OfflineData<dim, dim, Number> &offline_data,
                      const MultigridParameters parameters,
                      const Number mach_number)
      {
        using namespace dealii;

        /*
         * Set up multigrid operators and data structures:
         */

        const auto &discretization = offline_data.discretization();
        const auto &triangulation = discretization.triangulation();
        const unsigned int n_levels = triangulation.n_global_levels();
        const unsigned int min_level =
            std::min(parameters.gmg_min_level, n_levels - 1);
        MGLevelObject<IndexSet> relevant_sets(0, n_levels - 1);

        const auto &dof_handler = discretization.dof_handler_cg();
        const auto &dof_handler_hyp = discretization.dof_handler();
        for (unsigned int level = 0; level < n_levels; ++level) {
          relevant_sets[level] =
              dealii::DoFTools::extract_locally_relevant_level_dofs(dof_handler,
                                                                    level);
        }

        // First index CG, second index hyperbolic ansatz
        std::vector<const dealii::DoFHandler<dim> *> dof_handlers = {
            &dof_handler, &dof_handler_hyp};

        mg_constrained_dofs_.initialize(dof_handler, relevant_sets);

        // First index full quadrature, second index lumped quadrature
        std::vector<dealii::Quadrature<1>> quadratures = {
            discretization.quadrature_1d()[0],
            discretization.nodal_quadrature_1d()[0]};

        typename MatrixFree<dim, float>::AdditionalData additional_data_level;
        additional_data_level.tasks_parallel_scheme =
            MatrixFree<dim, float>::AdditionalData::none;
        level_matrix_free_.resize(min_level, n_levels - 1);
        level_sound_speed_cg_.resize(min_level, n_levels - 1);
        level_elliptic_matrices_.resize(min_level, n_levels - 1);

        for (unsigned int level = min_level; level < n_levels; ++level) {
          additional_data_level.mg_level = level;

          AffineConstraints<float> level_constraints(relevant_sets[level],
                                                     relevant_sets[level]);
          level_constraints.close();

          AffineConstraints<float> dummy;
          dummy.close();
          std::vector<const dealii::AffineConstraints<float> *>
              level_constraints_list = {&level_constraints, &dummy};

          level_matrix_free_[level].reinit(discretization.mapping(),
                                           dof_handlers,
                                           level_constraints_list,
                                           quadratures,
                                           additional_data_level);

          level_matrix_free_[level].initialize_dof_vector(
              level_sound_speed_cg_[level],
              /* cg */ 0);

          level_elliptic_matrices_[level].initialize(level_matrix_free_[level],
                                                     mach_number);
        }

        mg_transfer_.build(
            dof_handler, mg_constrained_dofs_, level_matrix_free_);
      }


      void update_smoother(const OfflineData<dim, dim, Number> &offline_data,
                           const MultigridParameters parameters,
                           const ScalarVector &sound_speed_cg,
                           const Number time_factor) const
      {
        using namespace dealii;
        const auto &dof_handler =
            offline_data.discretization().dof_handler_cg();

        MGLevelObject<typename Preconditioner::AdditionalData> smoother_data(
            level_matrix_free_.min_level(), level_matrix_free_.max_level());

        mg_transfer_.interpolate_to_mg(
            dof_handler, level_sound_speed_cg_, sound_speed_cg);

        for (unsigned int level = level_matrix_free_.min_level();
             level <= level_matrix_free_.max_level();
             ++level) {

          level_elliptic_matrices_[level].set_data(level_sound_speed_cg_[level],
                                                   time_factor);
          smoother_data[level].preconditioner =
              std::make_shared<dealii::DiagonalMatrix<ScalarVectorFloat>>();
          level_elliptic_matrices_[level].compute_diagonal(
              *smoother_data[level].preconditioner);

          if (level == level_matrix_free_.min_level()) {
            smoother_data[level].degree = dealii::numbers::invalid_unsigned_int;
            smoother_data[level].eig_cg_n_iterations = 500;
            smoother_data[level].smoothing_range = 1e-3;
          } else {
            smoother_data[level].degree = parameters.gmg_smoother_degree;
            smoother_data[level].eig_cg_n_iterations =
                parameters.gmg_smoother_n_cg_iter;
            smoother_data[level].smoothing_range =
                parameters.gmg_smoother_range;
            if (parameters.gmg_smoother_n_cg_iter == 0)
              smoother_data[level].max_eigenvalue =
                  parameters.gmg_smoother_max_eig;
          }
        }

        relaxation_.initialize(level_elliptic_matrices_, smoother_data);

        /*
         * Set up coarse solver:
         */

        create(coarse_grid_solver_, relaxation_);

        /*
         * Set up preconditioner:
         */

        create(mg_matrix_, level_elliptic_matrices_);
        create(mg_,
               *mg_matrix_,
               *coarse_grid_solver_,
               mg_transfer_,
               relaxation_,
               relaxation_,
               level_elliptic_matrices_.min_level(),
               level_elliptic_matrices_.max_level());
        create(preconditioner_, dof_handler, *mg_, mg_transfer_);
      }


      void vmult(ScalarVector &dst, const ScalarVector &src) const
      {
        Assert(dst.get_partitioner() == src.get_partitioner(),
               dealii::ExcMessage("src and dst have 2 different partitioners"));
        preconditioner_->vmult(dst, src);
      }


      void Tvmult(ScalarVector &dst, const ScalarVector &src) const
      {
        vmult(dst, src);
      }

    private:
      //@}
      /**
       * @name Internal data
       */
      //@{

      dealii::MGConstrainedDoFs mg_constrained_dofs_;
      dealii::MGLevelObject<dealii::MatrixFree<dim, float>> level_matrix_free_;
      MGTransfer<dim, float> mg_transfer_;
      mutable dealii::MGLevelObject<EllipticOperator<dim, float>>
          level_elliptic_matrices_;
      mutable dealii::MGLevelObject<
          dealii::LinearAlgebra::distributed::Vector<float>>
          level_sound_speed_cg_;

      mutable dealii::mg::SmootherRelaxation<Preconditioner, ScalarVectorFloat>
          relaxation_;

      mutable std::unique_ptr<
          dealii::MGCoarseGridApplySmoother<ScalarVectorFloat>>
          coarse_grid_solver_;

      mutable std::unique_ptr<dealii::mg::Matrix<ScalarVectorFloat>> mg_matrix_;
      mutable std::unique_ptr<dealii::Multigrid<ScalarVectorFloat>> mg_;
      mutable std::unique_ptr<dealii::PreconditionMG<dim,
                                                     ScalarVectorFloat,
                                                     MGTransfer<dim, float>>>
          preconditioner_;
      //@}
    };
  } // namespace EulerBarotropicAllMach
} // namespace ryujin
