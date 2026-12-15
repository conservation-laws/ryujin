//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/linear_algebra/multicomponent_vector.h>

#include <iostream>

/*
 * Test scalar read and write access of MultiComponentVectorView.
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

  ryujin::MultiComponentVector<double> scalar_vector;
  scalar_vector.reinit_with_scalar_partitioner(scalar_partitioner, 1);

  ryujin::MultiComponentVector<double> state_vector;
  state_vector.reinit_with_vector_partitioner(vector_partitioner, 4);

  const auto scalar_vector_view = scalar_vector.view<1>();
  const auto state_vector_view = state_vector.view<4>();

  for (unsigned int i = 0; i < 12; ++i) {
    scalar_vector_view.write_entry<double>(i, i);

    const double v = 10. * i;
    const dealii::Tensor<1, 4, double> tensor{{v, v + 1., v + 2., v + 3.}};
    state_vector_view.write_tensor<double>(tensor, i);
  }

  std::cout << "Scalar vector:\n";
  for (unsigned int i = 0; i < 12; ++i) {
    std::cout << scalar_vector_view.read_entry<double>(i) << "\n";
  }

  std::cout << "\nState vector:\n";
  for (unsigned int i = 0; i < 12; ++i) {
    std::cout << state_vector_view.read_tensor<double>(i) << "\n";
  }
}
