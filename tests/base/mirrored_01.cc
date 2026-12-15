//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/base/gpu.h>
#include <ryujin/base/loop.h>

#include <deal.II/base/mpi.h>

#include <iostream>

/*
 * Test ryujin::Mirrored: residency handling and read/write access via
 * view() on both memory spaces.
 */


struct Parameters {
  double gamma;
  double gamma_inverse;
  unsigned int n_iterations;
};

using HostSpace = dealii::MemorySpace::Host;
using DefaultSpace = dealii::MemorySpace::Default;


void print_status(const ryujin::Mirrored<Parameters> &mirrored)
{
  std::cout << "HostSpace resident == " << mirrored.is_resident<HostSpace>()
            << std::endl
            << "DefaultSpace resident == "
            << mirrored.is_resident<DefaultSpace>() << std::endl;
}


void print_on_host_space(const ryujin::Mirrored<Parameters> &mirrored)
{
  const auto *parameters = mirrored.view();

  std::cout << "Parameters on HostSpace: " << parameters->gamma << " "
            << parameters->gamma_inverse << " " << parameters->n_iterations
            << std::endl;
}


void print_on_default_space(const ryujin::Mirrored<Parameters> &mirrored)
{
  const auto *parameters = mirrored.view<DefaultSpace>();

  ryujin::Mirrored<double *> result(
      "result", 3, ryujin::TransferPolicy::explicit_transfers, DefaultSpace{});
  auto *result_data = result.view<DefaultSpace>();

  ryujin::loop<DefaultSpace, double>(
      "mirrored_01",
      [=](auto, const unsigned int) {
        result_data[0] = parameters->gamma;
        result_data[1] = parameters->gamma_inverse;
        result_data[2] = static_cast<double>(parameters->n_iterations);
      },
      0,
      0,
      1);

  result.copy_to_memory_space<HostSpace>();
  const auto *result_host = result.view<HostSpace>();

  std::cout << "Parameters on DefaultSpace: " << result_host[0] << " "
            << result_host[1] << " " << result_host[2] << std::endl;
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  ryujin::Mirrored<Parameters> mirrored("test parameters");

  std::cout << "After construction:" << std::endl;
  print_status(mirrored);

  {
    auto *parameters = mirrored.view();
    parameters->gamma = 1.5;
    parameters->gamma_inverse = 1. / 1.5;
    parameters->n_iterations = 42;
  }

  std::cout << std::endl;
  print_on_host_space(mirrored);

  std::cout << "\nAfter copy to DefaultSpace:" << std::endl;
  mirrored.copy_to_memory_space<DefaultSpace>();
  print_status(mirrored);
  print_on_default_space(mirrored);

  /* A parameter change: drop the mirror, update on the host, copy again. */

  std::cout << "\nAfter move to HostSpace:" << std::endl;
  mirrored.move_to_memory_space<HostSpace>();
  print_status(mirrored);

  {
    auto *parameters = mirrored.view();
    parameters->gamma = 2.5;
    parameters->gamma_inverse = 1. / 2.5;
  }

  std::cout << "\nAfter copy to DefaultSpace:" << std::endl;
  mirrored.copy_to_memory_space<DefaultSpace>();
  print_status(mirrored);
  print_on_default_space(mirrored);

  std::cout << "\nUsing TransferPolicy::implicit_transfers:" << std::endl;
  mirrored.set_transfer_policy(ryujin::TransferPolicy::implicit_transfers);

  mirrored.view()->n_iterations = 7;

  std::cout << "After a writable view on HostSpace:" << std::endl;
  print_status(mirrored);
  print_on_host_space(mirrored);

  std::cout << "After a read only view on DefaultSpace:" << std::endl;
  print_on_default_space(mirrored);
  print_status(mirrored);

  std::cout << "\nA second object constructed with implicit transfers:"
            << std::endl;

  ryujin::Mirrored<Parameters> mirrored_2(
      "test parameters 2", ryujin::TransferPolicy::implicit_transfers);

  {
    auto *parameters = mirrored_2.view();
    parameters->gamma = 3.5;
    parameters->gamma_inverse = 1. / 3.5;
    parameters->n_iterations = 3;
  }

  print_status(mirrored_2);
  print_on_default_space(mirrored_2);
  print_status(mirrored_2);

  std::cout << "\nUsing TransferPolicy::implicit_transfers_host_resident:"
            << std::endl;

  ryujin::Mirrored<Parameters> mirrored_3(
      "test parameters 3",
      ryujin::TransferPolicy::implicit_transfers_host_resident);

  std::cout << "HostSpace pinned == " << mirrored_3.is_pinned<HostSpace>()
            << std::endl
            << "DefaultSpace pinned == " << mirrored_3.is_pinned<DefaultSpace>()
            << std::endl;

  Parameters *host_pointer = mirrored_3.view();
  host_pointer->gamma = 4.5;
  host_pointer->gamma_inverse = 1. / 4.5;
  host_pointer->n_iterations = 4;

  print_on_default_space(mirrored_3);
  print_status(mirrored_3);

  mirrored_3.view()->n_iterations = 5;

  std::cout << "After a writable view on HostSpace:" << std::endl;
  print_status(mirrored_3);
  std::cout << "HostSpace pointer stable == "
            << (mirrored_3.view() == host_pointer) << std::endl;
  print_on_default_space(mirrored_3);
  print_status(mirrored_3);

  std::cout << "\nUsing TransferPolicy::implicit_transfers_default_resident:"
            << std::endl;

  ryujin::Mirrored<Parameters> mirrored_4("test parameters 4");

  {
    auto *parameters = mirrored_4.view();
    parameters->gamma = 5.5;
    parameters->gamma_inverse = 1. / 5.5;
    parameters->n_iterations = 6;
  }

  /* A writable host view is disallowed once the default space is pinned: */
  mirrored_4.copy_to_memory_space<DefaultSpace>();
  mirrored_4.set_transfer_policy(
      ryujin::TransferPolicy::implicit_transfers_default_resident);

  std::cout << "HostSpace pinned == " << mirrored_4.is_pinned<HostSpace>()
            << std::endl
            << "DefaultSpace pinned == " << mirrored_4.is_pinned<DefaultSpace>()
            << std::endl;

  const auto &const_mirrored_4 = mirrored_4;
  const Parameters *default_pointer = const_mirrored_4.view<DefaultSpace>();

  std::cout << "After a read only view on DefaultSpace:" << std::endl;
  print_status(mirrored_4);

  auto *writable_pointer = mirrored_4.view<DefaultSpace>();

  std::cout << "After a writable view on DefaultSpace:" << std::endl;
  print_status(mirrored_4);
  std::cout << "DefaultSpace pointer stable == "
            << (writable_pointer == default_pointer) << std::endl;
  print_on_default_space(mirrored_4);

  print_on_host_space(mirrored_4);
  print_status(mirrored_4);
}
