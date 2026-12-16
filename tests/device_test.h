//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/loop.h>
#include <ryujin/linear_algebra/multicomponent_vector.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/tensor.h>

#include <array>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <type_traits>
#include <utility>
#include <vector>

/*
 * Common helpers for the *-device tests: evaluate a kernel for a number of
 * states on the host or on the default memory space, and print the host
 * and device results next to each other.
 */

using HostSpace = dealii::MemorySpace::Host;
using DefaultSpace = dealii::MemorySpace::Default;


/*
 * Create a vector with @p n_comp components for @p n_states states.
 */
inline ryujin::MultiComponentVector<double>
create_vector(const unsigned int n_states, const unsigned int n_comp)
{
  dealii::IndexSet locally_owned(n_states);
  locally_owned.add_range(0, n_states);

  const auto scalar_partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(
          locally_owned, locally_owned, MPI_COMM_WORLD);

  ryujin::MultiComponentVector<double> vector;
  vector.reinit_with_scalar_partitioner(scalar_partitioner, n_comp);
  return vector;
}


/*
 * Append a number, or all entries of a tensor or array to @p result
 * starting at position @p k, and advance @p k.
 */

template <int n>
DEAL_II_HOST_DEVICE void
append(dealii::Tensor<1, n, double> &result, unsigned int &k, const double x)
{
  Assert(k < static_cast<unsigned int>(n), dealii::ExcInternalError());
  result[k++] = x;
}


template <int n, int rank, int m, typename T>
DEAL_II_HOST_DEVICE void append(dealii::Tensor<1, n, double> &result,
                                unsigned int &k,
                                const dealii::Tensor<rank, m, T> &x)
{
  for (unsigned int d = 0; d < m; ++d)
    append(result, k, x[d]);
}


template <int n, typename T, std::size_t m>
DEAL_II_HOST_DEVICE void append(dealii::Tensor<1, n, double> &result,
                                unsigned int &k,
                                const std::array<T, m> &x)
{
  for (unsigned int d = 0; d < m; ++d)
    append(result, k, x[d]);
}


/*
 * The names and the number of entries of the quantities that are stored
 * consecutively in a result.
 */
using Quantity = std::pair<const char *, unsigned int>;


/*
 * Return the total number of entries of all @p quantities.
 */
template <std::size_t n_quantities>
constexpr unsigned int n_entries(const Quantity (&quantities)[n_quantities])
{
  unsigned int result = 0;
  for (const auto &[name, size] : quantities)
    result += size;
  return result;
}


/*
 * Evaluate `kernel(i)` for i = 0, ..., n_states - 1 in the given memory
 * space and return the results. The kernel has to return a
 * dealii::Tensor<1, n, double>.
 */
template <typename MemorySpace, typename Kernel>
auto evaluate(const unsigned int n_states, const Kernel &kernel)
{
  using result_type = std::invoke_result_t<Kernel, unsigned int>;
  constexpr int n = result_type::dimension;

  auto vector = create_vector(n_states, n);
  vector.template move_to_memory_space<MemorySpace>();
  const auto view = vector.template view<n, MemorySpace>();

  ryujin::loop<MemorySpace, double>(
      "evaluate",
      [=](auto, const unsigned int i) { view.write_tensor(kernel(i), i); },
      0,
      0,
      n_states);

  vector.template move_to_memory_space<HostSpace>();
  const auto host_view = vector.template view<n, HostSpace>();

  std::vector<result_type> results(n_states);
  for (unsigned int i = 0; i < n_states; ++i)
    results[i] = host_view.template read_tensor<double>(i);
  return results;
}


/*
 * Print state independent constants computed on the host and on the
 * device.
 */
template <std::size_t n_constants, int n>
void print_constants(const char *const (&names)[n_constants],
                     const dealii::Tensor<1, n, double> &host,
                     const dealii::Tensor<1, n, double> &device)
{
  Assert(n_constants == n, dealii::ExcInternalError());
  for (unsigned int k = 0; k < n_constants; ++k) {
    std::cout << names[k] << " (host):   " << host[k] << "\n";
    std::cout << names[k] << " (device): " << device[k] << "\n";
  }
}


/*
 * Print the results of evaluate() for the host and the device.
 */
template <std::size_t n_quantities, int n>
void print_quantities(const Quantity (&quantities)[n_quantities],
                      const std::vector<dealii::Tensor<1, n, double>> &host,
                      const std::vector<dealii::Tensor<1, n, double>> &device)
{
  unsigned int offset = 0;
  for (const auto &[name, size] : quantities) {
    std::cout << "\n" << name << " (host):  ";
    for (const auto &result : host)
      for (unsigned int k = 0; k < size; ++k)
        std::cout << " " << result[offset + k];

    std::cout << "\n" << name << " (device):";
    for (const auto &result : device)
      for (unsigned int k = 0; k < size; ++k)
        std::cout << " " << result[offset + k];
    std::cout << "\n";

    offset += size;
  }
  Assert(offset == static_cast<unsigned int>(n), dealii::ExcInternalError());
}
