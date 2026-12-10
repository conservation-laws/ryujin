//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/linear_algebra/multicomponent_vector.h>

#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/point.h>

#include <string>

namespace ryujin
{
  namespace Interface
  {
    /**
     * The interface of InitialValues: it evaluates and interpolates the
     * initial (or an analytic) hyperbolic state at a given time, and the
     * initial precomputed values.
     *
     * @ingroup Interfaces
     */
    template <int dim, typename Number = double>
    class InitialValues : public dealii::ParameterAcceptor
    {
    public:
      /**
       * Return component @p component of the (conserved) initial state at
       * position @p point and time @p t.
       */
      virtual Number initial_state_value(const dealii::Point<dim> &point,
                                         Number t,
                                         unsigned int component = 0) const = 0;

      /**
       * Return component @p component of the initial precomputed values at
       * position @p point.
       */
      virtual Number
      initial_precomputed_value(const dealii::Point<dim> &point,
                                unsigned int component = 0) const = 0;

      /**
       * This routine computes and returns a hyperbolic state vector
       * populated with initial values for a specified time @p t.
       */
      virtual MultiComponentVector<Number>
      interpolate_hyperbolic_vector(Number t = 0) const = 0;

      /**
       * This routine computes and returns a vector populated with the
       * initial precomputed values.
       */
      virtual MultiComponentVector<Number>
      interpolate_initial_precomputed_vector() const = 0;

    protected:
      /**
       * Constructor.
       */
      explicit InitialValues(const std::string &subsection)
          : ParameterAcceptor(subsection)
      {
      }
    };
  } // namespace Interface
} // namespace ryujin
