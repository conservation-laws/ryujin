//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "skeleton.h"

#include <ryujin/concept/hyperbolic_description.h>
#include <ryujin/concept/parabolic_description.h>
#include <ryujin/driver/simulation.h>
#include <ryujin/interface/hyperbolic_module.h>
#include <ryujin/stub/parabolic_module.h>
#include <ryujin/typed/hyperbolic_module.template.h>
#include <ryujin/typed/initial_values.template.h>
#include <ryujin/typed/postprocessor.h>
#include <ryujin/typed/solution_transfer.template.h>

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>

#include <iostream>
#include <sstream>
#include <string>

//
// Test the layout of an additive split of two hyperbolic systems: the
// SplitSystem derives from the main system and owns the subordinate one,
// both read the same subsection. FirstDescription and SecondDescription
// name the compute kernels and share the InitialValues of the SplitSystem.
// The Description of the Simulation names the SplitSystem and the
// AdditiveModule, but no compute kernels. Check that the layout satisfies
// all concepts and that a Simulation can be constructed and initialized.
//

using namespace ryujin;

using Subordinate = Skeleton::HyperbolicSystem<3>;

struct SplitSystem : Skeleton::HyperbolicSystem<2> {
  SplitSystem(const std::string &subsection = "/HyperbolicSystem")
      : Skeleton::HyperbolicSystem<2>(subsection)
      , subordinate(subsection)
  {
  }

  Subordinate subordinate;
};


using FirstDescription = Skeleton::HyperbolicDescription<SplitSystem>;

struct SecondDescription : Skeleton::HyperbolicDescription<Subordinate> {
  template <int dim, typename Number>
  using InitialValues = FirstDescription::InitialValues<dim, Number>;
};


/* A skeleton of an additive split of a first and a second module. */
template <int dim, typename Number>
class AdditiveModule final : public Interface::HyperbolicModule<dim, Number>
{
  using Base = Interface::HyperbolicModule<dim, Number>;
  using State = StateVector<Number>;

public:
  using FirstModule = HyperbolicModule<FirstDescription, dim, Number>;
  using SecondModule = HyperbolicModule<SecondDescription, dim, Number>;

  AdditiveModule(
      const MPIEnsemble &mpi_ensemble,
      const Interface::OfflineData<dim, Number> &offline_data,
      const SplitSystem &system,
      const FirstDescription::InitialValues<dim, Number> &initial_values,
      const std::string &subsection)
      : Base(FirstModule::problem_dimension,
             FirstModule::n_precomputed_values,
             /*have_implicit_flux*/ false,
             subsection)
      , first_(mpi_ensemble,
               offline_data,
               system,
               initial_values,
               subsection + "/first stage")
      , second_(mpi_ensemble,
                offline_data,
                system.subordinate,
                initial_values,
                subsection + "/second stage")
  {
  }

  void prepare() override
  {
    first_.prepare();
    second_.prepare();
  }

  void reinit_state_vector(State &state_vector) const override
  {
    first_.reinit_state_vector(state_vector);
  }

  void prepare_state_vector(State &state_vector, Number t) const override
  {
    first_.prepare_state_vector(state_vector, t);
  }

  void fill_precomputed_values(State &state_vector) const override
  {
    first_.fill_precomputed_values(state_vector);
  }

  Number forward_euler_step(const State &,
                            typename Base::StageVectors,
                            typename Base::StageWeights,
                            State &,
                            Number,
                            Number,
                            Number) const override
  {
    AssertThrow(false, dealii::ExcNotImplemented());
    return Number(0.);
  }

  void print_solver_statistics(std::ostream &) const override {}

  const MultiComponentVector<Number> &initial_precomputed() const
  {
    return first_.initial_precomputed();
  }

private:
  FirstModule first_;
  SecondModule second_;
};


struct Description {
  using HyperbolicSystem = SplitSystem;

  template <int dim, typename Number>
  using InitialValues = FirstDescription::InitialValues<dim, Number>;

  template <typename ScalarNumber = double>
  using Limiter = FirstDescription::Limiter<ScalarNumber>;

  template <int dim, typename Number>
  using HyperbolicModule = AdditiveModule<dim, Number>;
};


namespace ryujin
{
  template <>
  auto InitialStateLibrary<SplitSystem, 1, NUMBER>::defaults()
      -> std::vector<Creator>
  {
    return Skeleton::initial_states<SplitSystem, 1, NUMBER>();
  }

  template <>
  auto InitialStateLibrary<SplitSystem, 2, NUMBER>::defaults()
      -> std::vector<Creator>
  {
    return Skeleton::initial_states<SplitSystem, 2, NUMBER>();
  }

  template <>
  auto InitialStateLibrary<SplitSystem, 3, NUMBER>::defaults()
      -> std::vector<Creator>
  {
    return Skeleton::initial_states<SplitSystem, 3, NUMBER>();
  }

  /* instantiations */

  template class InitialValues<SplitSystem, 1, NUMBER>;
  template class InitialValues<SplitSystem, 2, NUMBER>;
  template class InitialValues<SplitSystem, 3, NUMBER>;

  template class HyperbolicModule<FirstDescription, 1, NUMBER>;
  template class HyperbolicModule<FirstDescription, 2, NUMBER>;
  template class HyperbolicModule<FirstDescription, 3, NUMBER>;

  template class HyperbolicModule<SecondDescription, 1, NUMBER>;
  template class HyperbolicModule<SecondDescription, 2, NUMBER>;
  template class HyperbolicModule<SecondDescription, 3, NUMBER>;

  template class SolutionTransfer<Description, 1, 1, NUMBER>;
  template class SolutionTransfer<Description, 2, 2, NUMBER>;
  template class SolutionTransfer<Description, 3, 3, NUMBER>;

  template class Postprocessor<Description, 1, NUMBER>;
  template class Postprocessor<Description, 2, NUMBER>;
  template class Postprocessor<Description, 3, NUMBER>;
} // namespace ryujin


template <typename HD, int dim>
constexpr bool has_kernels =
    Concept::HyperbolicModuleDescription<HD, dim, NUMBER>;


template <int dim>
void test()
{
  using PD = StubParabolicDescription;

  constexpr bool hyperbolic =
      Concept::HyperbolicDescription<Description, dim, NUMBER>;
  constexpr bool parabolic =
      Concept::ParabolicDescription<PD, Description, dim, dim, NUMBER>;

  std::cout << "dim = " << dim << std::endl;
  std::cout << "  Description:" << std::endl;
  std::cout << "    HyperbolicDescription:       " << hyperbolic << std::endl;
  std::cout << "    ParabolicDescription:        " << parabolic << std::endl;
  std::cout << "    HyperbolicModuleDescription: "
            << has_kernels<Description, dim> << std::endl;
  std::cout << "  FirstDescription:" << std::endl;
  std::cout << "    HyperbolicModuleDescription: "
            << has_kernels<FirstDescription, dim> << std::endl;
  std::cout << "  SecondDescription:" << std::endl;
  std::cout << "    HyperbolicModuleDescription: "
            << has_kernels<SecondDescription, dim> << std::endl;

  {
    Simulation<dim, dim, NUMBER, Description, PD> simulation(MPI_COMM_SELF);

    /* A single entry sets the parameter of both hyperbolic systems: */
    std::stringstream parameters;
    parameters << "subsection B - Equation\n"
               << "  set skeleton parameter = 2.5\n"
               << "end\n";
    dealii::ParameterAcceptor::initialize(parameters);

    const auto &system = simulation.hyperbolic_system();
    const auto &split_system = dynamic_cast<const SplitSystem &>(system);
    const auto &module = simulation.hyperbolic_module();

    using Module = Description::HyperbolicModule<dim, NUMBER>;
    constexpr auto n_first = Module::FirstModule::n_precomputed_values;
    constexpr auto n_second = Module::SecondModule::n_precomputed_values;

    std::cout << "  Simulation:" << std::endl;
    std::cout << "    main parameter:              " << split_system.parameter()
              << std::endl;
    std::cout << "    subordinate parameter:       "
              << split_system.subordinate.parameter() << std::endl;
    std::cout << "    number of state names:       "
              << system.state_names(dim).size() << std::endl;
    std::cout << "    module precomputed values:   "
              << module.n_precomputed_values() << std::endl;
    std::cout << "    first stage precomputed:     " << n_first << std::endl;
    std::cout << "    second stage precomputed:    " << n_second << std::endl;
  }

  dealii::ParameterAcceptor::clear();
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  std::cout << std::boolalpha;

  test<1>();
  test<2>();
  test<3>();

  return 0;
}
