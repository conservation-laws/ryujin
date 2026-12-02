##
## SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
## Copyright (C) 2020 - 2026 by the ryujin authors
##

#
# Sanity check:
#

get_filename_component(_source "${CMAKE_CURRENT_SOURCE_DIR}" REALPATH)
get_filename_component(_build  "${CMAKE_CURRENT_BINARY_DIR}" REALPATH)
if("${_source}" STREQUAL "${_build}")
  message(FATAL_ERROR
    "\nRefusing to configure the project in the source directory. This "
    "operation would globber important files. You need to configure in a "
    "separate build directory. It is easiest to simply invoke $ make, which "
    "will configure ryujin in the directory ./build.\n"
    "You will need to clean up ./CMakeCache.txt and ./CMakeFiles by hand, "
    "or by running $ make cleanup_insource which will delete these files "
    "and directories for you"
    )
endif()

#
# Set up deal.II
#

set(RYUJIN_VERSION 2.5.0)

cmake_minimum_required(VERSION 3.15)
set(CMAKE_EXPORT_COMPILE_COMMANDS 1)
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

find_package(deal.II 9.6 REQUIRED HINTS ${DEAL_II_DIR} $ENV{DEAL_II_DIR})

set(CMAKE_BUILD_TYPE "Release" CACHE STRING
  "Choose the type of build, options are: Debug, Release"
  )
deal_ii_initialize_cached_variables()

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/macros/macro_ryujin_query_git_information.cmake)
ryujin_query_git_information()

# Work around a typo in the deal.II CMake configuration:
if(EXISTS ${DEAL_II_GIT_CONFIG})
  include(${DEAL_II_GIT_CONFIG})
else()
  string(REPLACE
    "Git.cmake" "ConfigGit.cmake" DEAL_II_GIT_CONFIG "${DEAL_II_GIT_CONFIG}"
    )
  if(EXISTS ${DEAL_II_GIT_CONFIG})
    include(${DEAL_II_GIT_CONFIG})
  endif()
endif()

message(STATUS "  dealii: ${DEAL_II_GIT_REVISION}")
message(STATUS "  ryujin: ${GIT_REVISION}")

if(NOT DEAL_II_WITH_MPI OR NOT DEAL_II_WITH_P4EST)
  message(FATAL_ERROR
    "Need a deal.II library with mpi and p4est support enabled."
    )
endif()

project(ryujin VERSION ${RYUJIN_VERSION} LANGUAGES CXX)

#
# Compile-time options:
#

set(NUMBER "double" CACHE STRING "The principal floating point type")

option(DEBUG_EXPENSIVE_BOUNDS_CHECK "Debug: enable debug code paths for additional limiter bounds checks" OFF)
option(DEBUG_OUTPUT "Debug: enable detailed time-step output" OFF)
option(DEBUG_SANITIZER "Debug: enable address and UBSAN sanitizers for DEBUG build" OFF)
option(DEBUG_SYMMETRY_CHECK "Debug: enable debug code paths that verify d_ij, c_ij, m_ij for (anti)symmetry" OFF)
option(DEBUG_SETUP_TIMINGS "Debug: enable timers for all setup phases of Discretization and OfflineData" OFF)
option(WITH_64BIT_OFFSETS "Use 64 bit offsets into the data arrays of sparse matrices (needed if nonzeros times components per MPI rank exceed 2^32)" OFF)
option(DENORMALS_ARE_ZERO "Set the \"denormals are zero\" and \"flush to zero\" bits in the MXCSR register" ON)

option(WITH_DEAL_II_THREADS "Enable deal.II threading support" OFF)

option(CMAKE_INSTALL_RPATH_USE_LINK_PATH "Set the rpath of the library to the external link paths on installation" ON)
mark_as_advanced(CMAKE_INSTALL_RPATH_USE_LINK_PATH)

#
# External packages:
#

# Doxygen:

option(WITH_DOXYGEN "Build documentation with doxygen" OFF)

# FTXUI:

if("${WITH_FTXUI}" STREQUAL "")
  #
  # The terminal dashboard needs std::format with floating point support,
  # let's  check whether it is available:
  #
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS "${CMAKE_CXX20_STANDARD_COMPILE_OPTION}")
  check_cxx_source_compiles(
    "
    #include <format>
    #include <string>
    int main()
    {
      const std::string s = std::format(\"{:.2f} {:>6}\", 1.5, 42);
      return s.empty();
    }
    "
    RYUJIN_HAVE_STD_FORMAT)
  unset(CMAKE_REQUIRED_FLAGS)
endif()
option(WITH_FTXUI "Render the terminal output with the FTXUI library (git submodule)" ${RYUJIN_HAVE_STD_FORMAT})

# miniaudio:

find_path(MINIAUDIO_INCLUDE_DIR miniaudio.h
  PATH_SUFFIXES miniaudio
  PATHS ${CMAKE_CURRENT_SOURCE_DIR}/miniaudio
  )
mark_as_advanced(MINIAUDIO_INCLUDE_DIR)
set(_have_miniaudio OFF)
if(WITH_FTXUI AND MINIAUDIO_INCLUDE_DIR)
  set(_have_miniaudio ON)
endif()
option(WITH_MINIAUDIO "Play music on the dashboard and the arcade splash screen with the miniaudio library (system header or checked out in miniaudio/)" ${_have_miniaudio})

# likwid:

option(WITH_LIKWID "Compile and link against the likwid instrumentation library" OFF)

# nvtx:

option(WITH_NVTX "Compile and link against the NVIDIA Tools Extension (NVTX) library and annotate compute sections for the CUDA profiler" OFF)

# openmp:

if("${WITH_OPENMP}" STREQUAL "")
  find_package(OpenMP QUIET)
endif()
option(WITH_OPENMP "Enable threading support via OpenMP" ${OpenMP_FOUND})

# eospac:

if("${WITH_EOSPAC}" STREQUAL "")
  find_package(EOSPAC QUIET)
endif()
option(WITH_EOSPAC "Add support for the EOSPAC suite" ${EOSPAC_FOUND})

# gdal:

if("${WITH_GDAL}" STREQUAL "")
  find_package(GDAL QUIET)
endif()
option(WITH_GDAL "Compile and link against the gdal library" ${GDAL_FOUND})

#
# Set up compiler flags:
#

# We require at least C++20:
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
  string(APPEND DEAL_II_CXX_FLAGS " -fdiagnostics-color=always")
  string(REPLACE "-Qunused-arguments" "" DEAL_II_CXX_FLAGS "${DEAL_II_CXX_FLAGS}")
  string(REPLACE "-Qunused-arguments" "" DEAL_II_WARNING_FLAGS "${DEAL_II_WARNING_FLAGS}")
  string(REPLACE "-ffp-exception-behavior=strict" "" DEAL_II_CXX_FLAGS_DEBUG "${DEAL_II_CXX_FLAGS_DEBUG}")
  string(APPEND DEAL_II_CXX_FLAGS " -Wno-missing-braces -Wno-unknown-pragmas")

  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 12.0)
    string(APPEND DEAL_II_CXX_FLAGS " -Wno-overloaded-virtual")
  endif()

  if("${NUMBER}" STREQUAL "float")
    string(APPEND DEAL_II_CXX_FLAGS " -Wno-float-conversion")
  endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  string(APPEND DEAL_II_CXX_FLAGS " -Xclang -fcolor-diagnostics")

  #
  # This is finally fixed in clang-16 (by updating the C++20 support to the
  # latest defect correction). For earlier versions, silence the warning.
  #
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "16.0.0")
    string(APPEND DEAL_II_CXX_FLAGS " -Wno-ambiguous-reversed-operator")
  endif()
endif()

if(DEBUG_SANITIZER)
  string(APPEND DEAL_II_CXX_FLAGS_DEBUG
    " -fsanitize=address,undefined,leak -fsanitize-address-use-after-return=always -fsanitize-address-use-after-scope"
    )
  string(APPEND DEAL_II_LINKER_FLAGS_DEBUG
    " -fsanitize=address,undefined,leak -fsanitize-address-use-after-return=always -fsanitize-address-use-after-scope"
    )
endif()

# Respect user overrides performed via CMAKE_CXX_FLAGS/CMAKE_EXE_LINKER_FLAGS
string(APPEND DEAL_II_CXX_FLAGS " $ENV{CXXFLAGS} ${CMAKE_CXX_FLAGS}")

#
# Workaround: Remove any unwanted -std=c++17 flags that might be set in
# DEAL_II_CXX_FLAGS. This is unfortunately the case for some deal.II
# versions packaged in Debian and Ubuntu.
#
string(REPLACE "-std=c++17" "" DEAL_II_CXX_FLAGS "${DEAL_II_CXX_FLAGS}")

string(APPEND DEAL_II_CXX_FLAGS_DEBUG " ${CMAKE_CXX_FLAGS_DEBUG}")
string(APPEND DEAL_II_CXX_FLAGS_RELEASE " ${CMAKE_CXX_FLAGS_RELEASE}")
string(APPEND DEAL_II_LINKER_FLAGS " $ENV{LDFLAGS} ${CMAKE_EXE_LINKER_FLAGS}")
set(CMAKE_CXX_FLAGS "")
set(CMAKE_CXX_FLAGS_RELEASE "")
set(CMAKE_CXX_FLAGS_DEBUG "")
set(CMAKE_EXE_LINKER_FLAGS "")

#
# Feature configuration:
#

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/macros/macro_ryujin_check_submodule.cmake)
ryujin_check_submodule(simd-math)

set(EXTERNAL_TARGETS)
set(PRIVATE_EXTERNAL_TARGETS)

if(WITH_EOSPAC)
  find_package(EOSPAC REQUIRED)
  list(APPEND EXTERNAL_TARGETS "Eospac::Eospac6")
endif()

if(WITH_FTXUI)
  ryujin_check_submodule(ftxui WITH_FTXUI)
  set(FTXUI_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  set(FTXUI_QUIET ON CACHE BOOL "" FORCE)
  add_subdirectory(ftxui EXCLUDE_FROM_ALL)
  # Hide the cache variables of the bundled FTXUI library:
  get_cmake_property(_cache_variables CACHE_VARIABLES)
  list(FILTER _cache_variables INCLUDE REGEX "^FTXUI_")
  mark_as_advanced(${_cache_variables} CLANG_TIDY_EXE iwyu_path)
  # The static FTXUI libraries end up in the shared library libryujin.so:
  set_target_properties(screen dom component PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    )
  list(APPEND PRIVATE_EXTERNAL_TARGETS "ftxui::dom" "ftxui::component")
endif()

if(WITH_MINIAUDIO)
  if(NOT MINIAUDIO_INCLUDE_DIR)
    message(FATAL_ERROR
      "The miniaudio library is missing. Install it, or run\n"
      "  $ git clone https://github.com/mackron/miniaudio\n"
      "in the source directory, or configure with -DWITH_MINIAUDIO=OFF\n"
      )
  endif()
  message(STATUS "Using miniaudio from ${MINIAUDIO_INCLUDE_DIR}")
  # miniaudio loads the audio backends at run time with dlopen():
  find_package(Threads REQUIRED)
  list(APPEND PRIVATE_EXTERNAL_TARGETS "Threads::Threads" ${CMAKE_DL_LIBS})
endif()

if(WITH_GDAL)
  find_package(GDAL REQUIRED)
  list(APPEND EXTERNAL_TARGETS "GDAL::GDAL")
endif()

if(WITH_LIKWID)
  find_package(LIKWID REQUIRED)
  list(APPEND EXTERNAL_TARGETS "Likwid::Likwid")
endif()

if(WITH_NVTX)
  find_package(NVTX REQUIRED)
  list(APPEND EXTERNAL_TARGETS "Nvtx::Nvtx")
endif()

if(WITH_OPENMP)
  find_package(OpenMP REQUIRED)
  list(APPEND EXTERNAL_TARGETS "OpenMP::OpenMP_CXX")
endif()

#
# Set up the rest:
#

include(GNUInstallDirs)

set_property(GLOBAL PROPERTY RYUJIN_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/macros/macro_ryujin_setup_target.cmake)

add_subdirectory(source)
add_subdirectory(cmake/config)

install(FILES COPYING.md README.md
  DESTINATION ${CMAKE_INSTALL_DOCDIR}
  )

file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/run/")
file(CREATE_LINK "${PROJECT_SOURCE_DIR}/prm" "${PROJECT_BINARY_DIR}/run/prm" SYMBOLIC)
install(DIRECTORY prm DESTINATION ${CMAKE_INSTALL_DOCDIR})

enable_testing()
add_subdirectory(tests)

IF(WITH_DOXYGEN)
  add_subdirectory(doc)
ENDIF()
