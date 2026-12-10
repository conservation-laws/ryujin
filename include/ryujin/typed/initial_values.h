//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2020 - 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/base/mpi_ensemble.h>
#include <ryujin/base/observer_pointer.h>
#include <ryujin/interface/initial_values.h>
#include <ryujin/interface/offline_data.h>
#include <ryujin/interface/parabolic_system.h>
#include <ryujin/typed/initial_state.h>

#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/tensor.h>

#include <functional>
#include <memory>
#include <vector>

namespace ryujin
{
  /**
   * A class implementing a number of different initial value
   * configurations.
   *
   * Given a position @p point the member function
   * InitialValues::initial_state() returns the corresponding (conserved)
   * initial state. The function is used to interpolate initial values and
   * enforce Dirichlet boundary conditions. For the latter, the the
   * function signature has an additional parameter @p t denoting the
   * current time to allow for time-dependent (in-flow) Dirichlet data.
   *
   * For validation purposes a number of analytic solutions are implemented
   * as well.
   *
   * @ingroup Typed
   */
  template <typename HyperbolicSystem, int dim, typename Number = double>
  class InitialValues final : public Interface::InitialValues<dim, Number>
  {
  public:
    /**
     * @name Typedefs and constexpr constants
     */
    //@{

    using View = typename HyperbolicSystem::template View<dim, Number>;

    static constexpr auto problem_dimension = View::problem_dimension;

    using state_type = typename View::state_type;

    static constexpr auto n_initial_precomputed_values =
        View::n_initial_precomputed_values;

    using initial_precomputed_type = typename View::initial_precomputed_type;

    //@}
    /**
     * @name Constructor and setup
     */
    //@{

    /**
     * Constructor.
     */
    InitialValues(const MPIEnsemble &mpi_ensemble,
                  const Interface::OfflineData<dim, Number> &offline_data,
                  const HyperbolicSystem &hyperbolic_system,
                  const Interface::ParabolicSystem &parabolic_system,
                  const std::string &subsection = "/InitialValues");

    /**
     * Callback for ParameterAcceptor::initialize(). After we read in
     * configuration parameters from the parameter file we have to do some
     * (minor) preparatory work in this class to precompute some initial
     * state values. Do this with a callback.
     */
    void parse_parameters_callback();

    //@}
    /**
     * @name Interpolate initial states
     */
    //@{

    /**
     * Given a position @p point returns the corresponding (conserved)
     * initial state. The function is used to interpolate initial values
     * and enforce Dirichlet boundary conditions. For the latter, the
     * function signature has an additional parameter @p t denoting the
     * current time to allow for time-dependent (in-flow) Dirichlet data.
     */
    DEAL_II_ALWAYS_INLINE inline state_type
    initial_state(const dealii::Point<dim> &point, Number t) const
    {
      return initial_state_(point, t);
    }

    Number initial_state_value(const dealii::Point<dim> &point,
                               Number t,
                               unsigned int component = 0) const override
    {
      AssertIndexRange(component, problem_dimension);
      return initial_state(point, t)[component];
    }

    /**
     * Given a position @p point returns the corresponding precomputed
     * initial values, i.e., the quantities that are derived from the
     * initial state and that remain constant throughout the computation
     * (such as, for example, the bathymetry of the shallow water
     * equations).
     */
    DEAL_II_ALWAYS_INLINE inline initial_precomputed_type
    initial_precomputed(const dealii::Point<dim> &point) const
    {
      return initial_precomputed_(point);
    }

    Number initial_precomputed_value(const dealii::Point<dim> &point,
                                     unsigned int component = 0) const override
    {
      AssertIndexRange(component, n_initial_precomputed_values);
      return initial_precomputed(point)[component];
    }

    /**
     * This routine computes and returns a hyperbolic state vector
     * populated with initial values for a specified time @p t.
     */
    MultiComponentVector<Number>
    interpolate_hyperbolic_vector(Number t = 0) const override;

    /**
     * This routine computes and returns a vector populated with the
     * precomputed initial values returned by initial_precomputed().
     */
    MultiComponentVector<Number>
    interpolate_initial_precomputed_vector() const override;

  private:
    //@}
    /**
     * @name Run time options
     */
    //@{

    std::string configuration_;

    dealii::Point<dim> initial_position_;

    dealii::Tensor<1, dim> initial_direction_;

    Number perturbation_;

    //@}
    /**
     * @name Internal data
     */
    //@{

    const MPIEnsemble &mpi_ensemble_;

    dealii::ObserverPointer<const Interface::OfflineData<dim, Number>>
        offline_data_;
    dealii::ObserverPointer<const HyperbolicSystem> hyperbolic_system_;
    dealii::ObserverPointer<const Interface::ParabolicSystem> parabolic_system_;

    std::vector<std::unique_ptr<InitialState<HyperbolicSystem, dim, Number>>>
        initial_state_list_;

    std::function<state_type(const dealii::Point<dim> &, Number)>
        initial_state_;

    std::function<initial_precomputed_type(const dealii::Point<dim> &)>
        initial_precomputed_;

    //@}
  };

} // namespace ryujin
