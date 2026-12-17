//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/linear_algebra/state_vector.h>

#include <deal.II/base/exceptions.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ryujin
{
  template <typename Description, int dim, typename Number>
  class Postprocessor;

  namespace Interface
  {
    /**
     * The description-free interface of a Postprocessor: the extraction
     * of selected (and postprocessed) components out of a state vector.
     *
     * A component can be selected by any of its conserved, primitive,
     * precomputed, initial-precomputed, or parabolic name. In addition, the
     * following postprocessed quantities can be selected:
     *
     *  - "schlieren_&lt;name&gt;": the magnitude of the gradient of the
     *    component &lt;name&gt;,
     *    \f[
     *      q_i = \Big|\frac{1}{m_i}\sum_{j\in \mathcal{J}(i)}
     *            \mathbf{c}_{ij} u_j\Big|;
     *    \f]
     *  - "vorticity_&lt;name&gt;": the curl of the vector field formed by the
     *    component &lt;name&gt; and its dim - 1 subsequent components, in 2D
     *    the (signed) scalar curl, in 3D the magnitude of the curl,
     *    \f[
     *      \mathbf q_i = \frac{1}{m_i}\sum_{j\in \mathcal{J}(i)}
     *                    \mathbf{c}_{ij} \times \mathbf{u}_j.
     *    \f]
     *
     * Further quantities can be made selectable by name with
     * register_quantities().
     *
     * A single postprocessor serves several callers: every caller stores
     * the selection returned by prepare() and passes it to extract().
     *
     * Intended usage:
     * ```
     * const auto selection = postprocessor.prepare(selected_component_names);
     * // ...
     * const auto components = postprocessor.extract(selection, state_vector);
     * // or
     * postprocessor.extract(selection, state_vector, indices, n_points,
     * values);
     * ```
     *
     * @ingroup Interfaces
     */
    template <int dim, typename Number = double>
    class Postprocessor
    {
    public:
      /**
       * Destructor.
       */
      virtual ~Postprocessor() = default;

      /**
       * A selection of quantities as returned by prepare().
       */
      class Selection
      {
      public:
        /**
         * Return the number of selected quantities.
         */
        unsigned int size() const
        {
          return static_cast<unsigned int>(quantities.size());
        }

      private:
        template <typename, int, typename>
        friend class ryujin::Postprocessor;

        /**
         * The components to extract: every selected component, and the
         * operands of every postprocessed quantity, each a section and the
         * index in the list of names of the section.
         */
        std::vector<std::pair<std::uint8_t, unsigned int>> components;

        /**
         * The selected quantities: the operation, and the position of its
         * first operand in components.
         */
        std::vector<std::pair<std::uint8_t, unsigned int>> quantities;
      };

      /**
       * A callback that computes a group of registered quantities for the
       * given state vector and returns them as one scalar vector per
       * registered name. The returned reference has to remain valid until
       * the calling extract() function returns.
       */
      using Callback = std::function<const std::vector<ScalarVector<Number>> &(
          const StateVector<Number> &)>;

      /**
       * Register a group of quantities that can be selected by the given
       * @p names. The @p callback is invoked on the host, once per call to
       * extract(), if at least one name of the group is selected.
       *
       * @note Quantities have to be registered before they are selected
       * with prepare(). A name must not be registered twice and must not
       * coincide with the name of a component of the hyperbolic or
       * parabolic system. In release mode an invalid registration is
       * ignored.
       */
      void register_quantities(const std::vector<std::string> &names,
                               Callback callback) const;

      /**
       * Look up the list of @p selected component names and return the
       * corresponding selection.
       *
       * @note The component names are read from the hyperbolic and
       * parabolic system when this function is called. It must thus be
       * called after the run time parameters have been parsed.
       */
      virtual Selection
      prepare(const std::vector<std::string> &selected) const = 0;

      /**
       * Extract all quantities of @p selection out of @p state_vector and
       * return them as a vector of host vectors with one entry per selected
       * quantity, in the order in which the quantities have been selected
       * in prepare().
       *
       * @note Only the locally owned range of the returned vectors is
       * populated: the ghost values are not updated. Postprocessed
       * quantities have their constrained degrees of freedom populated.
       *
       * @note A component of the dynamic state that is not stored in the
       * finite element space of the ansatz is returned as a copy with the
       * partitioner of that vector.
       */
      virtual std::vector<ScalarHostVector<Number>>
      extract(const Selection &selection,
              const StateVector<Number> &state_vector) const = 0;

      /**
       * Extract all quantities of @p selection at the degrees of freedom
       * indices[p], p = 0, ..., n_points - 1, out of @p state_vector:
       * ```
       * values[p * selection.size() + k] = value of the k-th selected
       *                                    component at indices[p].
       * ```
       *
       * The extraction runs on the memory space selected_memory_space_t,
       * and both pointers refer to it. Depending on the transfer policy of
       * the individual vectors this either asserts that the memory space is
       * resident, or triggers an implicit memory transfer.
       *
       * @note Postprocessed quantities, and components of the dynamic
       * state that are not stored in the finite element space of the
       * ansatz, cannot be extracted at points.
       */
      virtual void extract(const Selection &selection,
                           const StateVector<Number> &state_vector,
                           const unsigned int *indices,
                           const unsigned int n_points,
                           Number *values) const = 0;

    protected:
      /**
       * The registered groups of quantities: the names and the callback. A
       * registered quantity is identified by its position in the
       * concatenated list of names.
       */
      mutable std::vector<std::pair<std::vector<std::string>, Callback>>
          registrations_;
    };


#ifndef DOXYGEN
    template <int dim, typename Number>
    void Postprocessor<dim, Number>::register_quantities(
        const std::vector<std::string> &names, Callback callback) const
    {
      bool valid = !names.empty() && callback;
      for (const auto &name : names) {
        valid &= std::count(names.begin(), names.end(), name) == 1;
        for (const auto &it : registrations_)
          valid &= std::count(it.first.begin(), it.first.end(), name) == 0;
      }

      Assert(valid,
             dealii::ExcMessage("A registration requires a callback and at "
                                "least one name that is not yet registered."));

      if (valid)
        registrations_.emplace_back(names, std::move(callback));
    }
#endif
  } // namespace Interface
} // namespace ryujin
