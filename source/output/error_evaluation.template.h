//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/computing_timer.h>
#include <ryujin/base/convenience_macros.h>
#include <ryujin/output/error_evaluation.h>

#include <deal.II/base/function.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/vector_tools.templates.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace ryujin
{
  using namespace dealii;

  template <int structdim, int dim, typename Number>
  ErrorEvaluation<structdim, dim, Number>::ErrorEvaluation(
      const Interface::Simulation<structdim, dim, Number> &simulation,
      const std::string &subsection /*= "ErrorEvaluation"*/)
      : ParameterAcceptor(subsection)
      , Interface::Task<Number>("error evaluation", TaskPhase::pre_step)
      , simulation_(simulation)
      , mpi_ensemble_(simulation.mpi_ensemble())
      , offline_data_(&simulation.offline_data())
      , postprocessor_(simulation.postprocessor())
      , base_name_("")
  {
    this->trigger_ = std::make_unique<Trigger<Number>>();
    this->trigger_->add_parameters(*this);

    error_quantities_ = simulation.hyperbolic_system().state_names(dim);

    add_parameter("error quantities",
                  error_quantities_,
                  "List of conserved, primitive, precomputed, or parabolic "
                  "quantities used in the computation of the error norms.");

    error_norms_ = {"Linf", "L1", "L2"};
    add_parameter("error norms",
                  error_norms_,
                  "List of norms that are computed and reported (in the given "
                  "order). Valid choices are Linf, L1, and L2.");

    error_normalize_ = true;
    add_parameter("error normalize",
                  error_normalize_,
                  "Flag to control whether the error should be normalized by "
                  "the corresponding norm of the analytic solution.");

    error_reference_ = ErrorReference::interpolant;
    add_parameter("error reference",
                  error_reference_,
                  "Reference for the error: the nodal interpolant of the "
                  "analytic solution (interpolant), or the analytic solution "
                  "itself (exact). The latter is only available for "
                  "conserved quantities.");
  }


  template <int structdim, int dim, typename Number>
  void ErrorEvaluation<structdim, dim, Number>::initialize(
      TaskContext<Number> &context)
  {
    RYUJIN_DEBUG_ANNOUNCE();

    base_name_ = context.base_name;

    selection_ = postprocessor_.prepare(error_quantities_);

    component_indices_.clear();
    if (error_reference_ == ErrorReference::exact) {
      const auto &names = simulation_.hyperbolic_system().state_names(dim);
      for (const auto &quantity : error_quantities_) {
        const auto it = std::find(names.begin(), names.end(), quantity);
        AssertThrow(it != names.end(),
                    dealii::ExcMessage("The error with respect to the exact "
                                       "solution can only be computed for "
                                       "conserved quantities, but \"" +
                                       quantity + "\" is not one."));
        component_indices_.push_back(std::distance(names.begin(), it));
      }
    }

    AssertThrow(!error_norms_.empty(),
                dealii::ExcMessage("No error norms selected."));
    for (const auto &norm : error_norms_) {
      AssertThrow(norm == "Linf" || norm == "L1" || norm == "L2",
                  dealii::ExcMessage("Invalid norm: \"" + norm +
                                     "\" is not one of Linf, L1, or L2."));
    }

    /* Reset the log file and write out a header: */

    if (mpi_ensemble_.world_rank() != 0)
      return;

    std::ofstream output(base_name_ + "-error.log",
                         std::ofstream::out | std::ofstream::trunc);

    output << "# " << description() << " summed over quantities: ";
    for (std::size_t k = 0; k < error_quantities_.size(); ++k)
      output << (k == 0 ? "" : ", ") << error_quantities_[k];
    output << "\n";

    if (error_normalize_)
      output << "# (each error is normalized by the corresponding norm of the "
                "analytic solution)\n";

    output << "# time t";
    for (const auto &norm : error_norms_)
      output << "\t" << norm;
    output << "\n" << std::flush;
  }


  template <int structdim, int dim, typename Number>
  void
  ErrorEvaluation<structdim, dim, Number>::execute(TaskContext<Number> &context)
  {
    if (!this->trigger_->fire(context))
      return;

    RYUJIN_DEBUG_ANNOUNCE();

    const auto norms = compute(simulation_.state_vector(), context.t);

    if (mpi_ensemble_.world_rank() != 0)
      return;

    std::ofstream output(base_name_ + "-error.log",
                         std::ofstream::out | std::ofstream::app);
    output << std::scientific << std::setprecision(14);

    output << context.t;
    for (const auto &norm : norms)
      output << "\t" << norm;
    output << "\n" << std::flush;
  }


  template <int structdim, int dim, typename Number>
  void ErrorEvaluation<structdim, dim, Number>::finalize(
      TaskContext<Number> &context)
  {
    RYUJIN_DEBUG_ANNOUNCE();

    const auto norms = compute(simulation_.state_vector(), context.t);

    dealii::types::global_dof_index n_global_dofs = 0;
    if (mpi_ensemble_.ensemble_rank() == 0)
      n_global_dofs = dealii::Utilities::MPI::sum(
          simulation_.discretization().dof_handler().n_dofs(),
          mpi_ensemble_.ensemble_leader_communicator());

    if (mpi_ensemble_.world_rank() != 0)
      return;

    std::cout << description() << " at final time \n";
    std::cout << std::setprecision(16);
    std::cout << "#dofs = " << n_global_dofs << std::endl;
    std::cout << "t     = " << context.t << std::endl;

    for (std::size_t n = 0; n < error_norms_.size(); ++n) {
      const auto &name = error_norms_[n];
      std::cout << name << std::string(6 - name.size(), ' ') << "= " << norms[n]
                << std::endl;
    }
  }


  template <int structdim, int dim, typename Number>
  std::vector<Number> ErrorEvaluation<structdim, dim, Number>::compute(
      const StateVector<Number> &state_vector, Number t) const
  {
    RYUJIN_DEBUG_ANNOUNCE();

    StateVector<Number> analytic;
    if (error_reference_ == ErrorReference::interpolant)
      simulation_.interpolate_analytic_solution(analytic, t);

    ComputingTimer::Scope scope("time step [X]   - compute error");

    const auto &discretization = simulation_.discretization();
    const auto &communicator = mpi_ensemble_.ensemble_communicator();

    Vector<Number> difference_per_cell(
        discretization.triangulation().n_active_cells());

    /*
     * Compute the selected norm of the difference between the finite
     * element function given by @p vector and the function @p function. For
     * ErrorReference::interpolant the function is zero and the Linf norm
     * is the maximum over all nodes:
     */
    const auto compute_norm = [&](const ScalarHostVector<Number> &vector,
                                  const Function<dim, Number> &function,
                                  const std::string &norm) -> Number {
      const auto integrate = [&](const auto &quadrature, const auto type) {
        VectorTools::integrate_difference(discretization.mapping(),
                                          discretization.dof_handler(),
                                          vector,
                                          function,
                                          difference_per_cell,
                                          quadrature,
                                          type);
      };

      if (norm == "Linf") {
        if (error_reference_ == ErrorReference::interpolant)
          return vector.linfty_norm();

        Number result = 0.;
        for (const auto *quadrature :
             {&discretization.nodal_quadrature(),
              &discretization.quadrature_high_order()}) {
          integrate(*quadrature, VectorTools::Linfty_norm);
          result = std::max(result, difference_per_cell.linfty_norm());
        }
        return Utilities::MPI::max(result, communicator);
      }

      integrate(discretization.quadrature_high_order(),
                norm == "L1" ? VectorTools::L1_norm : VectorTools::L2_norm);

      if (norm == "L1")
        return Utilities::MPI::sum(difference_per_cell.l1_norm(), communicator);

      return Number(std::sqrt(Utilities::MPI::sum(
          std::pow(difference_per_cell.l2_norm(), 2), communicator)));
    };

    std::vector<Number> norms(error_norms_.size(), Number(0.));

    /*
     * Add the norms of the difference between @p vector and @p function to
     * norms, normalized by the norms of the difference between
     * @p reference and @p function:
     */
    const auto add_norms = [&](const ScalarHostVector<Number> &vector,
                               const ScalarHostVector<Number> &reference,
                               const Function<dim, Number> &function) {
      for (std::size_t n = 0; n < error_norms_.size(); ++n) {
        const auto &norm = error_norms_[n];
        const auto error = compute_norm(vector, function, norm);
        norms[n] += error_normalize_
                        ? error / compute_norm(reference, function, norm)
                        : error;
      }
    };

    auto error_components = postprocessor_.extract(selection_, state_vector);
    auto analytic_components =
        error_reference_ == ErrorReference::interpolant
            ? postprocessor_.extract(selection_, analytic)
            : std::vector<ScalarHostVector<Number>>();
    for (auto &it : analytic_components)
      it.update_ghost_values();

    /*
     * A zero vector: its difference to the exact solution is the
     * analytic solution, whose norm is used for the normalization:
     */
    ScalarHostVector<Number> delta_analytic;
    if (error_reference_ == ErrorReference::exact && error_normalize_) {
      delta_analytic.reinit(offline_data_->scalar_partitioner());
      delta_analytic.update_ghost_values();
    }

    /* Loop over all selected components: */
    for (std::size_t k = 0; k < error_quantities_.size(); ++k) {
      auto &error_component = error_components[k];

      /* Populate constrained dofs due to periodicity: */
      offline_data_->affine_constraints().distribute(error_component);
      error_component.update_ghost_values();

      if (error_reference_ == ErrorReference::interpolant) {
        const auto &analytic_component = analytic_components[k];
        error_component -= analytic_component;
        add_norms(error_component,
                  analytic_component,
                  Functions::ZeroFunction<dim, Number>());

      } else {
        const ScalarFunctionFromFunctionObject<dim, Number> exact_function(
            [&, component = component_indices_[k]](const Point<dim> &point) {
              return simulation_.initial_values().initial_state_value(
                  point, t, component);
            });
        add_norms(error_component, delta_analytic, exact_function);
      }
    }

    /*
     * Sum up over all participating MPI ranks. Note: we only perform this
     * operation on "peer" ranks zero:
     */

    if (mpi_ensemble_.ensemble_rank() == 0 && mpi_ensemble_.n_ensembles() > 1)
      for (auto &norm : norms)
        norm = Utilities::MPI::sum(
            norm, mpi_ensemble_.ensemble_leader_communicator());

    return norms;
  }


  template <int structdim, int dim, typename Number>
  std::string ErrorEvaluation<structdim, dim, Number>::description() const
  {
    std::string result =
        error_normalize_ ? "Normalized consolidated " : "Consolidated ";

    /* Join the norms in natural language: "Linf, L1, and L2" */
    const auto n = error_norms_.size();
    for (std::size_t i = 0; i < n; ++i) {
      if (i > 0)
        result += (n == 2) ? " and " : (i + 1 == n ? ", and " : ", ");
      result += error_norms_[i];
    }

    result += " errors";

    if (error_reference_ == ErrorReference::exact)
      result += " (with respect to the exact solution)";

    return result;
  }

} // namespace ryujin
