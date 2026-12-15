//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/linear_algebra/multicomponent_vector.h>

#include <iostream>

/*
 * Test MultiComponentVectorView::extract_component() on both memory spaces.
 */

template <typename MemorySpace>
using Vector = dealii::LinearAlgebra::distributed::Vector<double, MemorySpace>;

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
  state_vector.reinit_with_vector_partitioner(vector_partitioner, 4);

  using HostSpace = dealii::MemorySpace::Host;
  using DefaultSpace = dealii::MemorySpace::Default;

  for (unsigned int i = 0; i < 12; ++i) {
    const double v = 10. * i;
    const dealii::Tensor<1, 4, double> tensor{{v, v + 1., v + 2., v + 3.}};
    state_vector.view<4>().write_tensor<double>(tensor, i);
  }

  const auto print = [](const auto &vector) {
    for (unsigned int i = 0; i < 12; ++i)
      std::cout << vector.local_element(i) << (i == 11 ? "\n" : " ");
  };

  const auto times_two = [](const double value) { return 2. * value; };

  /* extract_component() on the host memory space: */

  Vector<HostSpace> component(scalar_partitioner);
  Vector<HostSpace> scaled(scalar_partitioner);

  {
    const auto view = state_vector.view<4, HostSpace>();
    view.extract_component(component, 2);
    view.extract_component(scaled, 1, times_two);
  }

  std::cout << "Component 2 extracted on HostSpace:\n";
  print(component);
  std::cout << "Component 1 extracted on HostSpace (scaled by 2):\n";
  print(scaled);

  /* extract_component() on the default memory space: */

  state_vector.move_to_memory_space<DefaultSpace>();

  Vector<DefaultSpace> device_component(scalar_partitioner);
  Vector<DefaultSpace> device_scaled(scalar_partitioner);

  {
    const auto view = state_vector.view<4, DefaultSpace>();
    view.extract_component(device_component, 2);
    view.extract_component(device_scaled, 1, times_two);
  }

  component.import_elements(device_component, dealii::VectorOperation::insert);
  scaled.import_elements(device_scaled, dealii::VectorOperation::insert);

  std::cout << "Component 2 extracted on DefaultSpace:\n";
  print(component);
  std::cout << "Component 1 extracted on DefaultSpace (scaled by 2):\n";
  print(scaled);
}
