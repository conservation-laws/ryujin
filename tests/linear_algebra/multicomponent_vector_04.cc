//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/base/loop.h>
#include <ryujin/linear_algebra/multicomponent_vector.h>

#include <iostream>

/*
 * Test TransferPolicy::implicit_transfers: a read-only view triggers an
 * implicit copy, a writable view an implicit move.
 */

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  const auto all_indices = dealii::complete_index_set(12);
  const auto scalar_partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(
          all_indices, all_indices, MPI_COMM_WORLD);
  const auto vector_partitioner =
      ryujin::create_vector_partitioner(scalar_partitioner, 4);

  ryujin::MultiComponentVector<double> state_vector;
  state_vector.reinit_with_vector_partitioner(
      vector_partitioner, 4, ryujin::TransferPolicy::implicit_transfers);

  using HostSpace = dealii::MemorySpace::Host;
  using DefaultSpace = dealii::MemorySpace::Default;

  const auto print_status = [&]() {
    std::cout << "HostSpace resident == "
              << state_vector.is_resident<HostSpace>() << std::endl
              << "DefaultSpace resident == "
              << state_vector.is_resident<DefaultSpace>() << std::endl;
  };

  print_status();

  for (unsigned int i = 0; i < 12; ++i) {
    const double v = 10. * i;
    const dealii::Tensor<1, 4, double> tensor{{v, v + 1., v + 2., v + 3.}};
    state_vector.view<4>().write_tensor<double>(tensor, i);
  }

  /* A read-only view performs an implicit copy: */

  const auto &const_vector = state_vector;
  {
    [[maybe_unused]] const auto view =
        const_vector.template view<4, DefaultSpace>();
  }
  std::cout << "After read-only view<DefaultSpace>:" << std::endl;
  print_status();

  /* A writable view performs an implicit move invalidating the host: */

  {
    const auto view = state_vector.template view<4, DefaultSpace>();
    std::cout << "After writable view<DefaultSpace>:" << std::endl;
    print_status();

    ryujin::loop<DefaultSpace, double>(
        "test",
        [=](auto, const unsigned int i) {
          auto a = view.read_tensor(i);
          a *= 10.;
          view.write_tensor(a, i);
        },
        0,
        0,
        3);
  }

  /* A read-only host view performs an implicit copy back: */

  {
    const auto view = const_vector.template view<4, HostSpace>();
    std::cout << "After read-only view<HostSpace>:" << std::endl;
    print_status();

    std::cout << "\nState vector:\n";
    for (unsigned int i = 0; i < 8; i += 1) {
      std::cout << view.template read_tensor<double>(i) << "\n";
    }
  }

  /* A writable host view invalidates the device mirror: */

  {
    [[maybe_unused]] const auto view =
        state_vector.template view<4, HostSpace>();
  }
  std::cout << "After writable view<HostSpace>:" << std::endl;
  print_status();

  /* Read the data back through a host view: */

  std::cout << "\nState vector:\n";
  for (unsigned int i = 0; i < 8; i += 1) {
    std::cout << state_vector.view<4>().read_tensor<double>(i) << "\n";
  }
}
