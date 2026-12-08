//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2020 - 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/computing_timer.h>
#include <ryujin/base/convenience_macros.h>
#include <ryujin/output/vtu_output.h>

#include <deal.II/base/function_parser.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <algorithm>


namespace ryujin
{
  using namespace dealii;


  template <int structdim, int dim, typename Number>
  VTUOutput<structdim, dim, Number>::VTUOutput(
      const Interface::Simulation<structdim, dim, Number> &simulation,
      bool levelsets /*= false*/,
      const std::string &subsection /*= "VTUOutput"*/)
      : ParameterAcceptor(subsection)
      , Interface::Task<Number>(levelsets ? "vtu levelsets" : "vtu output",
                                TaskPhase::pre_step)
      , levelsets_(levelsets)
      , simulation_(simulation)
      , mpi_ensemble_(simulation.mpi_ensemble())
      , offline_data_(&simulation.offline_data())
      , postprocessor_(simulation.postprocessor())
  {
    this->trigger_ = std::make_unique<Trigger<Number>>();
    this->trigger_->add_parameters(*this);

    const auto &hyperbolic_system = simulation.hyperbolic_system();
    const auto &state_names = hyperbolic_system.state_names(dim);
    vtu_output_quantities_ = state_names;

    const auto &initial_names =
        hyperbolic_system.initial_precomputed_names(dim);
    vtu_output_quantities_.insert(vtu_output_quantities_.end(),
                                  initial_names.begin(),
                                  initial_names.end());

    Assert(state_names.size() > 0,
           dealii::ExcMessage("Need at least one scalar quantitity"));
    vtu_output_quantities_.push_back("schlieren_" + state_names[0]);

    add_parameter(
        "output quantities",
        vtu_output_quantities_,
        "List of conserved, primitive, precomputed, postprocessed "
        "(schlieren_<name>, vorticity_<name>), or registered task quantities "
        "that will be written to the vtu files.");

#if DEAL_II_VERSION_GTE(9, 9, 0)
    output_mode_ = VTUOutputMode::send_to_rank_0;
#else
    output_mode_ = VTUOutputMode::mpi_io;
#endif
    add_parameter("output mode",
                  output_mode_,
                  "How to write out the vtu record in parallel. \"mpi io\": "
                  "a single vtu file written with MPI IO; \"send to rank 0\": "
                  "a single vtu file written by rank 0, works on all file "
                  "systems (requires deal.II 9.9 or newer); \"pvtu record\": "
                  "one vtu file per rank and a pvtu record");

    if (levelsets_)
      add_parameter("manifolds",
                    manifolds_,
                    "List of level set functions. The description is used to "
                    "only output cells that intersect the given level set.");

    output_analytic_solution_ = false;
    add_parameter(
        "output analytic solution",
        output_analytic_solution_,
        "Also write out the analytic solution (as provided by the initial "
        "values) with file name prefix \"<basename>-analytic_solution\"");

    beta_ = 10.;
    add_parameter("schlieren beta",
                  beta_,
                  "Beta factor used in the exponential scale for the schlieren "
                  "and vorticity plots");

    recompute_bounds_ = true;
    add_parameter(
        "schlieren recompute bounds",
        recompute_bounds_,
        "Recompute bounds for every output cycle. If set to false, bounds once "
        "at the beginning and reused thereafter.");
  }


  template <int structdim, int dim, typename Number>
  void VTUOutput<structdim, dim, Number>::register_quantity(
      const std::string &name,
      QuantityProvider provider,
      PrepareCallback prepare /*= {}*/)
  {
    RYUJIN_DEBUG_ANNOUNCE();

    AssertThrow(!name.empty(),
                dealii::ExcMessage("Registered quantity name must not be "
                                   "empty."));
    AssertThrow(static_cast<bool>(provider),
                dealii::ExcMessage("Quantity provider for \"" + name +
                                   "\" must not be empty."));
    AssertThrow(
        registered_quantities_.find(name) == registered_quantities_.end(),
        dealii::ExcMessage("Quantity \"" + name + "\" is already registered."));

    registered_quantities_.emplace(
        name, RegisteredQuantity{std::move(provider), std::move(prepare)});
  }


  template <int structdim, int dim, typename Number>
  void VTUOutput<structdim, dim, Number>::prepare(TaskContext<Number> &context)
  {
    RYUJIN_DEBUG_ANNOUNCE();

#if !DEAL_II_VERSION_GTE(9, 9, 0)
    AssertThrow(output_mode_ != VTUOutputMode::send_to_rank_0,
                dealii::ExcMessage("The output mode \"send to rank 0\" "
                                   "requires deal.II 9.9 or newer"));
#endif

    postprocessor_quantities_.clear();
    selected_providers_.clear();

    for (const auto &name : vtu_output_quantities_) {
      if (registered_quantities_.find(name) != registered_quantities_.end()) {
        if (std::find(selected_providers_.begin(),
                      selected_providers_.end(),
                      name) == selected_providers_.end())
          selected_providers_.push_back(name);
      } else {
        postprocessor_quantities_.push_back(name);
      }
    }

    if (postprocessor_quantities_.empty())
      selection_ = {};
    else
      selection_ = postprocessor_.prepare(postprocessor_quantities_);

    bounds_.clear();

    for (const auto &name : selected_providers_) {
      const auto &entry = registered_quantities_.at(name);
      if (entry.prepare)
        entry.prepare(context);
    }
  }


  template <int structdim, int dim, typename Number>
  void VTUOutput<structdim, dim, Number>::execute(TaskContext<Number> &context)
  {
    if (!this->trigger_->fire(context))
      return;

    RYUJIN_DEBUG_ANNOUNCE();

#ifdef DEBUG_OUTPUT
    std::cout << "        t = " << context.t << std::endl;
#endif

    ComputingTimer::Scope scope("time step [X]   - perform vtu output");
    context.info("scheduling output");

    const auto t = context.t;
    const auto cycle = this->trigger_->n_fired() - 1;
    const auto name = mpi_ensemble_.base_name(context.base_name);

    if (output_analytic_solution_) {
      StateVector<Number> analytic;
      simulation_.interpolate_analytic_solution(analytic, t);

      /* Apply boundary conditions and precompute values for output: */
      simulation_.prepare_state_vector(analytic, t);

      schedule_output(context, analytic, name + "-analytic_solution", t, cycle);
    }

    schedule_output(
        context, simulation_.state_vector(), name + "-solution", t, cycle);

    /*
     * Workaround: Manually reset bounds during the first output cycle
     * (which is often just a uniform flow field) to obtain a better
     * normalization:
     */
    if (cycle == 0)
      bounds_.clear();
  }


  template <int structdim, int dim, typename Number>
  void VTUOutput<structdim, dim, Number>::schedule_output(
      const TaskContext<Number> &context,
      const StateVector<Number> &state_vector,
      std::string name,
      Number t,
      unsigned int cycle)
  {
    RYUJIN_DEBUG_ANNOUNCE();

    if (levelsets_ && manifolds_.empty())
      return;

    /*
     * Extract quantities and store in ScalarHostVectors so that we can
     * call DataOut::add_data_vector()
     */

    std::vector<ScalarHostVector<Number>> selected_components;

    if (!postprocessor_quantities_.empty()) {
      selected_components = postprocessor_.extract(selection_, state_vector);

      /*
       * Normalize postprocessed quantities on an exponential scale:
       */

      const auto n_selected =
          static_cast<unsigned int>(selected_components.size());

      const auto is_postprocessed = [&](const unsigned int k) {
        const auto &quantity_name = postprocessor_quantities_[k];
        return quantity_name.rfind("schlieren_", 0) == 0 ||
               quantity_name.rfind("vorticity_", 0) == 0;
      };

      if (recompute_bounds_ || bounds_.size() != n_selected) {
        bounds_.assign(
            n_selected,
            std::make_pair(Number(0.), std::numeric_limits<Number>::max()));

        const unsigned int n_owned = offline_data_->n_locally_owned();

        for (unsigned int k = 0; k < n_selected; ++k) {
          if (!is_postprocessed(k))
            continue;

          auto &[q_max, q_min] = bounds_[k];
          for (unsigned int i = 0; i < n_owned; ++i) {
            const auto q = selected_components[k].local_element(i);
            q_max = std::max(q_max, std::abs(q));
            q_min = std::min(q_min, std::abs(q));
          }
          q_max = dealii::Utilities::MPI::max(
              q_max, mpi_ensemble_.ensemble_communicator());
          q_min = dealii::Utilities::MPI::min(
              q_min, mpi_ensemble_.ensemble_communicator());
          Assert(q_max >= q_min, dealii::ExcInternalError());
        }
      }

      {
        constexpr Number eps = std::numeric_limits<Number>::epsilon();
        constexpr Number floor = std::max(Number(1.0e-10), eps);

        const unsigned int n_owned = offline_data_->n_locally_owned();

        for (unsigned int k = 0; k < n_selected; ++k) {
          if (!is_postprocessed(k))
            continue;

          const auto &[q_max, q_min] = bounds_[k];
          for (unsigned int i = 0; i < n_owned; ++i) {
            auto &q = selected_components[k].local_element(i);
            /* clip off everything that is below the noise "floor": */
            const auto ratio =
                std::max(Number(0.), std::abs(q) - q_min - floor) /
                std::max(q_max - q_min, eps);

            const auto magnitude = Number(1.) - std::exp(-beta_ * ratio);
            q = std::copysign(magnitude, q);
          }
        }
      }
    }

    /*
     * Evaluate selected quantity providers before creating DataOut so that
     * all returned host vectors outlive DataOut::build_patches() and
     * data_out.reset():
     */

    std::vector<std::pair<std::string, ScalarHostVector<Number>>>
        provider_components;

    for (const auto &quantity_name : selected_providers_) {
      auto fields = registered_quantities_.at(quantity_name)
                        .provider(context, state_vector);
      for (auto &field : fields) {
        AssertThrow(
            !field.first.empty(),
            dealii::ExcMessage("Quantity provider for \"" + quantity_name +
                               "\" returned a field with an empty name."));
        provider_components.push_back(std::move(field));
      }
    }

    if (selected_components.empty() && provider_components.empty())
      return;

    /*
     * Attach data vectors to DataOut object:
     */

    auto data_out = std::make_unique<dealii::DataOut<structdim, dim>>();

    const auto attach_data_vector = [&](auto &data, const auto &field_name) {
      const auto &dof_handler_cg =
          simulation_.discretization().dof_handler_cg();
      const auto &dof_handler_dg =
          simulation_.discretization().dof_handler_dg();

      if (data.size() == dof_handler_cg.n_dofs()) {
        offline_data_->affine_constraints_cg().distribute(data);
        data.update_ghost_values();
        data_out->add_data_vector(dof_handler_cg, data, field_name);

      } else if (data.size() == dof_handler_dg.n_dofs()) {
        offline_data_->affine_constraints_dg().distribute(data);
        data.update_ghost_values();
        data_out->add_data_vector(dof_handler_dg, data, field_name);

      } else {
        AssertThrow(false,
                    dealii::ExcMessage("The selected solution component »" +
                                       field_name +
                                       "« is associated with an unknown dof "
                                       "handler"));
      }
    };

    for (unsigned int d = 0; d < selected_components.size(); ++d) {
      attach_data_vector(selected_components[d], postprocessor_quantities_[d]);
    }

    for (auto &[field_name, vector] : provider_components) {
      attach_data_vector(vector, field_name);
    }

    DataOutBase::VtkFlags flags(
        t, cycle, true, DataOutBase::CompressionLevel::best_speed);
    data_out->set_flags(flags);

    const auto &discretization = simulation_.discretization();
    const auto &mapping = discretization.mapping();
    const auto patch_order =
        std::max(1u, discretization.polynomial_degree()) - 1u;

    /* Perform output: */

    const auto write_out = [&](const std::string &prefix) {
      const auto comm = mpi_ensemble_.ensemble_communicator();
      const auto filename =
          prefix + "_" + Utilities::to_string(cycle, 6) + ".vtu";

      switch (output_mode_) {
      case VTUOutputMode::mpi_io:
        data_out->write_vtu_in_parallel(filename, comm);
        break;
      case VTUOutputMode::send_to_rank_0:
#if DEAL_II_VERSION_GTE(9, 9, 0)
        data_out->write_vtu_in_parallel(
            filename, comm, DataOutBase::ParallelWriteMode::send_to_rank_0);
#else
        AssertThrow(false,
                    dealii::ExcMessage("The output mode \"send to rank 0\" "
                                       "requires deal.II 9.9 or newer"));
#endif
        break;
      case VTUOutputMode::pvtu_record:
        data_out->write_vtu_with_pvtu_record("", prefix, cycle, comm, 6);
        break;
      }
    };

    if (!levelsets_) {
      data_out->build_patches(
          mapping, patch_order, DataOut<structdim, dim>::curved_inner_cells);
      write_out(name);
    }

    if (levelsets_ && manifolds_.size() != 0) {
      /*
       * Specify an output filter that selects only cells for output that are
       * in the viscinity of a specified set of output planes:
       */

      std::vector<std::shared_ptr<FunctionParser<dim>>> level_set_functions;
      for (const auto &expression : manifolds_)
        level_set_functions.emplace_back(
            std::make_shared<FunctionParser<dim>>(expression));

      data_out->set_cell_selection([level_set_functions](const auto &cell) {
        if (!cell->is_active() || cell->is_artificial())
          return false;

        for (const auto &function : level_set_functions) {

          unsigned int above = 0;
          unsigned int below = 0;

          for (unsigned int v : cell->vertex_indices()) {
            const auto vertex = cell->vertex(v);
            constexpr auto eps = std::numeric_limits<Number>::epsilon();
            if (function->value(vertex) >= 0. - 100. * eps)
              above++;
            if (function->value(vertex) <= 0. + 100. * eps)
              below++;
            if (above > 0 && below > 0)
              return true;
          }
        }
        return false;
      });

      data_out->build_patches(
          mapping, patch_order, DataOut<structdim, dim>::curved_inner_cells);
      write_out(name + "-levelsets");
    }

    /* Explicitly delete pointer to free up memory early: */
    data_out.reset();
  }

} // namespace ryujin
