//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2023 - 2026 by the ryujin authors
//

#include <ryujin/euler_aeos/equation_of_state_bumpy_barotropic_pressure.h>
#include <ryujin/euler_aeos/equation_of_state_function.h>
#include <ryujin/euler_aeos/equation_of_state_hayes.h>
#include <ryujin/euler_aeos/equation_of_state_jones_wilkins_lee.h>
#include <ryujin/euler_aeos/equation_of_state_noble_abel_stiffened_gas.h>
#include <ryujin/euler_aeos/equation_of_state_polytropic_gas.h>
#include <ryujin/euler_aeos/equation_of_state_pressureless.h>
#include <ryujin/euler_aeos/equation_of_state_simple_macaw.h>
#include <ryujin/euler_aeos/equation_of_state_van_der_waals.h>

#include <deal.II/base/array_view.h>
#include <deal.II/lac/vector.h>

#include <iomanip>
#include <iostream>

/*
 * Test the EOS library:
 */

using namespace ryujin::EquationsOfState;
using namespace ryujin;
using namespace dealii;

/*
 * Evaluate the equation of state for a single state and for an array of
 * states. The default test values can be replaced to accommodate a
 * specific EOS.
 */
void test(const ryujin::EquationOfState &eos,
          const double rho = 1.4,
          const double e = 1.0 / 1.4 / 0.4,
          const std::array<double, 5> &rho_array = {{1.4, 1.3, 1.2, 1.1, 1.0}},
          const std::array<double, 5> &e_array = {{0.3, 0.2, 0.1, 0.05, 0.025}})
{
  std::cout << std::setprecision(10);
  std::cout << std::scientific;
  std::cout << "name = " << eos.name() << std::endl;

  const auto p = eos.pressure(rho, e);

  std::cout << "input rho      = " << rho << std::endl
            << "input e        = " << e << std::endl
            << "output p       = " << p << std::endl
            << "check e_back   = " << eos.specific_internal_energy(rho, p)
            << std::endl
            << "check s        = " << eos.specific_entropy(rho, e) << std::endl
            << "check e_min    = " << eos.cold_curve_bound(rho) << std::endl
            << "check T        = " << eos.temperature(rho, e) << std::endl
            << "check c        = " << eos.speed_of_sound(rho, e) << std::endl;

  std::array<double, 5> p_array, e_back, c, T;
  for (unsigned int i = 0; i < 5; ++i) {
    p_array[i] = eos.pressure(rho_array[i], e_array[i]);
    e_back[i] = eos.specific_internal_energy(rho_array[i], p_array[i]);
    c[i] = eos.speed_of_sound(rho_array[i], e_array[i]);
    T[i] = eos.temperature(rho_array[i], e_array[i]);
  }

  const auto print_array = [](const std::string &name, const auto &array) {
    std::cout << name << " =";
    for (const auto &it : array)
      std::cout << " " << it;
    std::cout << std::endl;
  };

  print_array("input rho     ", rho_array);
  print_array("input e       ", e_array);
  print_array("output p      ", p_array);
  print_array("check e_back  ", e_back);
  print_array("check c       ", c);
  print_array("check T       ", T);
}

int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  /* polytropic gas */

  std::cout << "\nPolytropicGas with gamma=1.4" << std::endl;
  PolytropicGas polytropic_gas("");
  test(polytropic_gas);

  /* function */

  std::cout << "\nFunction (polytropic gas with gamma=1.4)" << std::endl;
  EquationsOfState::Function function("");
  test(function);

  /* noble Abel stiffened gas */

  std::cout << "\nNobleAbelStiffenedGas with gamma=1.4, b=0, q=0, pinf=0"
            << std::endl;
  NobleAbelStiffenedGas noble_abel_stiffened_gas("");
  test(noble_abel_stiffened_gas);

  std::cout
      << "\nNobleAbelStiffenedGas with gamma=1.4, b=0.2, q=0.00125, pinf=0.005"
      << std::endl;
  {
    std::stringstream parameters;
    parameters << "subsection noble abel stiffened gas\n"
               << "set gamma = 1.4\n"
               << "set covolume b = 0.2\n"
               << "set reference specific internal energy = 0.00125\n"
               << "set reference pressure = 0.005\n"
               << "end\n"
               << std::endl;
    ParameterAcceptor::initialize(parameters);
  }
  test(noble_abel_stiffened_gas);

  /* bumpy barotropic pressure */

  std::cout << "\nBumpyBarotropicPressure with gamma=1.4, b=0, q=0, pinf=0, "
               "rho_0=1, c_0=0.1, eps=0.01"
            << std::endl;
  BumpyBarotropicPressure bumpy_barotropic_pressure("");
  {
    std::stringstream parameters;
    parameters << "subsection bumpy barotropic pressure\n"
               << "set gamma = 1.4\n"
               << "set barotropic reference density = 1.0\n"
               << "set barotropic sound speed = 0.1\n"
               << "set barotropic bump width = 0.01\n"
               << "end\n"
               << std::endl;
    ParameterAcceptor::initialize(parameters);
  }
  test(bumpy_barotropic_pressure);

  /* For c_0 = 0 the barotropic constituent vanishes identically and we
   * have to reproduce the NobleAbelStiffenedGas results printed above: */

  std::cout << "\nBumpyBarotropicPressure with c_0=0 and gamma=1.4, b=0.2, "
               "q=0.00125, pinf=0.005"
            << std::endl;
  {
    std::stringstream parameters;
    parameters << "subsection bumpy barotropic pressure\n"
               << "set gamma = 1.4\n"
               << "set covolume b = 0.2\n"
               << "set reference specific internal energy = 0.00125\n"
               << "set reference pressure = 0.005\n"
               << "set barotropic sound speed = 0.0\n"
               << "end\n"
               << std::endl;
    ParameterAcceptor::initialize(parameters);
  }
  test(bumpy_barotropic_pressure);

  /* van der Waals */

  std::cout << "\nVanDerWaals with gamma=1.4, a=0, b=0" << std::endl;
  VanDerWaals van_der_waals("");
  test(van_der_waals);

  std::cout << "\nVanDerWaals with gamma=1.4, a=0.015, b=0.2" << std::endl;
  {
    std::stringstream parameters;
    parameters << "subsection van der waals\n"
               << "set gamma = 1.40\n"
               << "set covolume b = 0.2\n"
               << "set vdw a = 0.015\n"
               << "end\n"
               << std::endl;
    ParameterAcceptor::initialize(parameters);
  }
  test(van_der_waals);

  /* Jones Wilkins Lee */

  std::cout << "\nJonesWilkinsLee with omega=0.8938, A=6.3207e13, B=-4.472e9, "
               "R1=11.3, R2=1.13, rho_0=1895, q_0=0"
            << std::endl;
  JonesWilkinsLee jones_wilkins_lee("");
  test(jones_wilkins_lee);

  std::cout << "\nJonesWilkinsLee with omega=0.4, A=0, B=0, "
               "R1=1, R2=1, rho_0=1, q_0=0, c_v=1"
            << std::endl;
  {
    std::stringstream parameters;
    parameters << "subsection jones wilkins lee\n"
               << "set A     = 0\n"
               << "set B     = 0\n"
               << "set R1    = 1\n"
               << "set R2    = 1\n"
               << "set omega = 0.4\n"
               << "set rho_0 = 1\n"
               << "set q_0   = 0\n"
               << "set c_v   = 1\n"
               << "end\n"
               << std::endl;
    ParameterAcceptor::initialize(parameters);
  }
  test(jones_wilkins_lee);

  /* simple macaw */

  std::cout << "\nSimple Macaw with default parameters" << std::endl;
  SimpleMacaw simple_macaw("");
  {
    std::stringstream parameters;
    parameters << "subsection simple macaw\n"
               << "set A                           = 7.3\n"
               << "set B                           = 3.9\n"
               << "set Gamma                       = 0.5\n"
               << "set cvInf                       = 0.000389\n"
               << "set reference T0                = 150\n"
               << "set reference rho0              = 8.952\n"
               << "end\n"
               << std::endl;

    ParameterAcceptor::initialize(parameters);
  }
  test(simple_macaw,
       1.86,
       1.49017421e2,
       {{2., 2.5, 3., 3.5, 4.0}},
       {{1.5e2, 1.4e2, 1.3e2, 1.2e2, 1.1e2}});

  /* pressureless */

  std::cout << "\nPressureless" << std::endl;
  Pressureless pressureless("");
  test(pressureless);

  /* Hayes */

  std::cout << "\nHayes with default parameters" << std::endl;
  Hayes hayes("");
  {
    std::stringstream parameters;
    parameters << "subsection hayes\n"
               << "set N                           = 5.6\n"
               << "set k_0                         = 12.6\n"
               << "set gamma_0                     = 1.0715848\n"
               << "set c_v                         = 1.11e-3\n"
               << "set T_0                         = 298.15\n"
               << "set rho_0                       = 1.844\n"
               << "end\n"
               << std::endl;

    ParameterAcceptor::initialize(parameters);
  }
  test(hayes,
       2.0,
       0.01,
       {{2.1, 2.2, 2.3, 2.4, 2.5}},
       {{0.25, 0.3, 0.35, 0.4, 0.45}});

  return 0;
}
