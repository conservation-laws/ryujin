##
## SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
## Copyright (C) 2026 by the ryujin authors
##

add_library(object_euler_barotropic_all_mach OBJECT
  hyperbolic_module.cc
  initial_state_library.cc
  initial_values.cc
  parabolic_module.cc
  solution_transfer.cc
  )
set_target_properties(object_euler_barotropic_all_mach PROPERTIES LINKER_LANGUAGE CXX)
deal_ii_setup_target(object_euler_barotropic_all_mach)
target_link_libraries(object_euler_barotropic_all_mach object_core ${EXTERNAL_TARGETS})
