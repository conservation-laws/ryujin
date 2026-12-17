//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "isentropic_vortex.h"

#include <ryujin/driver/environment.h>
#include <ryujin/driver/scheduler.h>
#include <ryujin/driver/simulation.h>
#include <ryujin/euler/hyperbolic_description.h>
#include <ryujin/stub/parabolic_module.h>
#include <ryujin/typed/hyperbolic_module.h>
#include <ryujin/typed/solution_transfer.template.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>

//
// Test a Simulation with a custom hyperbolic module that derives from the
// HyperbolicModule of ryujin and replaces one of the two parts of the
// explicit Euler step: HalfStepModule halves the maximal time-step size
// returned by compute_tau_max(). We run the computation once with the
// HyperbolicModule of ryujin and half the CFL number, and once with
// HalfStepModule and the full CFL number. Both have to produce identical
// results.
//

using namespace ryujin;
using namespace dealii;

using PD = StubParabolicDescription;

constexpr int dim = 2;
using Number = NUMBER;


template <int dim, typename Number>
class HalfStepModule final
    : public HyperbolicModule<Euler::HyperbolicDescription, dim, Number>
{
  using Base = HyperbolicModule<Euler::HyperbolicDescription, dim, Number>;

public:
  using Base::Base;

  Number compute_tau_max(const StateVector<Number> &old_state_vector,
                         Number tau_max) const override
  {
    return Number(0.5) * Base::compute_tau_max(old_state_vector, tau_max);
  }
};


/*
 * The Euler equations with HalfStepModule as hyperbolic module:
 */
struct HalfStepDescription : Euler::HyperbolicDescription {
  template <int dim, typename Number>
  using HyperbolicModule = HalfStepModule<dim, Number>;
};


/*
 * Run a Simulation with the hyperbolic description HD, print the norms of
 * the final state, and return them.
 */
template <typename HD>
std::pair<double, double> run(const std::string &name, const double cfl)
{
  std::stringstream parameters;
  parameters << "subsection A - Scheduler\n"
             << "  set basename   = " << name << "\n"
             << "  set final time = 0.1\n"
             << "  set align time steps = false\n"
             << "end\n"
             << "subsection H - TimeIntegrator\n"
             << "  set cfl min = 0.2\n"
             << "  set cfl max = " << cfl << "\n"
             << "  set cfl recovery strategy = none\n"
             << "end\n"
             << isentropic_vortex_parameters;

  std::pair<double, double> norms;

  {
    Simulation<dim, dim, Number, HD, PD> simulation(MPI_COMM_WORLD);
    Scheduler<Number> scheduler(
        MPI_COMM_WORLD, {&simulation}, {}, [](const std::string &) {});

    ParameterAcceptor::initialize(parameters);
    scheduler.run();

    const auto &final_state = simulation.state_vector().state;
    final_state.template copy_to_memory_space<dealii::MemorySpace::Host>();

    const auto &state = final_state.deal_ii_vector();
    norms = {state.l1_norm(), state.l2_norm()};

    if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << name << ": l1 = " << std::scientific << std::setprecision(8)
                << norms.first << ", l2 = " << norms.second << std::endl;
  }

  ParameterAcceptor::clear();
  return norms;
}


int main(int argc, char *argv[])
{
  Environment environment(argc, argv);

  const auto full = run<Euler::HyperbolicDescription>("full", 0.9);
  const auto stock = run<Euler::HyperbolicDescription>("stock", 0.45);
  const auto custom = run<HalfStepDescription>("custom", 0.9);

  /* Both computations with half the step size perform the same arithmetic: */
  AssertThrow(stock == custom, ExcMessage("The results differ."));
  AssertThrow(stock != full, ExcMessage("The results do not differ."));

  return 0;
}
