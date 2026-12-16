//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/base/mpi_ensemble.h>
#include <ryujin/driver/checkpointing.h>
#include <ryujin/driver/environment.h>
#include <ryujin/driver/logger.h>
#include <ryujin/driver/scheduler.h>
#include <ryujin/driver/simulation.h>
#include <ryujin/euler/hyperbolic_description.h>
#include <ryujin/stub/parabolic_module.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>

#include "isentropic_vortex.h"

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

//
// Test a user defined task scheduled together with a Simulation: The task runs
// in the step phase after the Simulation, counts its executions, and stores the
// count in checkpoints. We run the computation once uninterrupted and once
// split into a first run that writes a checkpoint and a second run that resumes
// from it. Both have to report the same number of executions.
//

using namespace ryujin;
using namespace dealii;

using HD = Euler::HyperbolicDescription;
using PD = StubParabolicDescription;

constexpr int dim = 2;
using Number = NUMBER;


class TestTask final : public ParameterAcceptor, public Interface::Task<Number>
{
public:
  TestTask(const MPIEnsemble &mpi_ensemble)
      : ParameterAcceptor("/O - TestTask")
      , Interface::Task<Number>("test task", TaskPhase::step)
      , mpi_ensemble_(mpi_ensemble)
  {
  }

  void initialize(TaskContext<Number> & /*context*/) override
  {
    ++n_initialize_;
  }

  void prepare(TaskContext<Number> & /*context*/) override
  {
    ++n_prepare_;
  }

  void execute(TaskContext<Number> &context) override
  {
    /* The Simulation has already chosen tau: */
    AssertThrow(context.tau > Number(0.), ExcInternalError());

    ++n_execute_;
  }

  void save(boost::archive::binary_oarchive &archive) const override
  {
    archive << n_execute_;
  }

  void load(boost::archive::binary_iarchive &archive) override
  {
    archive >> n_execute_;
  }

  void finalize(TaskContext<Number> &context) override
  {
    if (mpi_ensemble_.world_rank() != 0)
      return;

    std::cout << "test task: initialize " << n_initialize_ << ", prepare "
              << n_prepare_ << ", execute " << n_execute_
              << ", t = " << std::fixed << std::setprecision(6) << context.t
              << std::endl;
  }

private:
  const MPIEnsemble &mpi_ensemble_;

  unsigned int n_initialize_ = 0;
  unsigned int n_prepare_ = 0;
  unsigned int n_execute_ = 0;
};


/*
 * Run the Simulation, the Logger, the test task, and checkpointing with the
 * given time loop and checkpointing parameters.
 */
void run(const std::string &time_loop_parameters,
         const std::string &checkpointing_parameters)
{
  std::stringstream parameters;
  parameters << "subsection A - Scheduler\n"
             << time_loop_parameters //
             << "  set tasks = test task, checkpointing\n"
             << "end\n"
             << isentropic_vortex_parameters //
             << "subsection H - TimeIntegrator\n"
             << "  set cfl min               = 0.2\n"
             << "  set cfl max               = 0.2\n"
             << "  set cfl recovery strategy = none\n"
             << "  set time stepping scheme  = erk 33\n"
             << "end\n"
             << "subsection M - Logger\n"
             << "  set terminal update interval = 0\n"
             << "end\n"
             << "subsection N - Checkpointing\n"
             << checkpointing_parameters //
             << "end\n";

  {
    Simulation<dim, dim, Number, HD, PD> simulation(MPI_COMM_WORLD);
    Logger<dim, dim, Number> logger(simulation, "/M - Logger");
    Checkpointing<dim, dim, Number> checkpointing(simulation,
                                                  "/N - Checkpointing");
    TestTask test_task(simulation.mpi_ensemble());
    Scheduler<Number> scheduler(
        MPI_COMM_WORLD, {&simulation, &logger}, {&test_task, &checkpointing});

    ParameterAcceptor::initialize(parameters);
    scheduler.run();
  }

  ParameterAcceptor::clear();
}


int main(int argc, char *argv[])
{
  Environment environment(argc, argv);

  /* An uninterrupted computation: */
  run("  set basename          = full\n"
      "  set final time        = 0.1\n"
      "  set timer granularity = 0.01\n"
      "  set align time steps  = true\n",
      "");

  /* A computation to half of the final time that writes a checkpoint: */
  run("  set basename          = split\n"
      "  set final time        = 0.05\n"
      "  set timer granularity = 0.01\n"
      "  set align time steps  = true\n",
      "  set trigger interval = 1.e-6\n");

  /* Resume the computation and run to the final time: */
  run("  set basename          = split\n"
      "  set final time        = 0.1\n"
      "  set timer granularity = 0.01\n"
      "  set align time steps  = true\n",
      "  set resume = true\n");

  return 0;
}
