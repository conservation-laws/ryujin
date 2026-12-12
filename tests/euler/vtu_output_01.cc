//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include <ryujin/driver/simulation.h>
#include <ryujin/euler/hyperbolic_description.h>
#include <ryujin/output/vtu_output.h>
#include <ryujin/stub/parabolic_module.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/utilities.h>
#include <deal.II/dofs/dof_tools.h>

#ifdef DEAL_II_WITH_ZLIB
#include <zlib.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

//
// Test VTUOutput::register_quantity():
//  1. Register multiple quantities and select only one alongside "rho":
//     only the selected quantity appears in the VTU (with expected values)
//     and unselected providers are not invoked.
//  2. Select only a multi-field (1-to-N) registered quantity (no
//     postprocessor quantities): all of its fields appear in the VTU.
//  3. Register quantities but do not list any of them in "output quantities":
//     none appear in the VTU and no provider/prepare callbacks are invoked.
//  4. Request an unregistered/invalid quantity in "output quantities":
//     prepare() throws.
//  5. A PrepareCallback failure on a selected registered quantity propagates
//     from prepare().
//

using namespace ryujin;
using namespace dealii;

using HyperbolicDescription = Euler::HyperbolicDescription;
using ParabolicDescription = StubParabolicDescription;

constexpr int dim = 2;
using Number = NUMBER;

using HyperbolicSystem = typename HyperbolicDescription::HyperbolicSystem;
using SystemView = typename HyperbolicSystem::template View<dim, Number>;
using FieldList = std::vector<std::pair<std::string, ScalarHostVector<Number>>>;


struct VTUFields {
  std::vector<std::string> names;
  std::map<std::string, std::pair<double, double>> minmax;
};


/*
 * Decode a VTU <DataArray> payload into doubles (zlib-compressed base64
 * binary or ASCII).
 */
std::vector<double> decode_data_array(const std::string &tag,
                                      const std::string &payload)
{
  const bool is_float32 = tag.find("type=\"Float32\"") != std::string::npos;

  if (tag.find("format=\"ascii\"") != std::string::npos) {
    std::istringstream iss(payload);
    std::vector<double> values;
    for (double v = 0.; iss >> v;)
      values.push_back(v);
    return values;
  }

  std::string encoded;
  for (const char c : payload)
    if (!std::isspace(static_cast<unsigned char>(c)))
      encoded.push_back(c);

  std::vector<unsigned char> raw;
#ifdef DEAL_II_WITH_ZLIB
  /* 4 x uint32 VTK compression header (16 bytes = 24 base64 chars) + stream: */
  const auto hdr_bytes = Utilities::decode_base64(encoded.substr(0, 24));
  std::uint32_t header[4];
  std::memcpy(header, hdr_bytes.data(), sizeof(header));

  const auto compressed = Utilities::decode_base64(encoded.substr(24));
  raw.resize(header[1]);
  uLongf dest_len = static_cast<uLongf>(raw.size());
  const int err = uncompress(raw.data(),
                             &dest_len,
                             compressed.data(),
                             static_cast<uLong>(compressed.size()));
  AssertThrow(err == Z_OK && dest_len == header[1], ExcInternalError());
#else
  AssertThrow(false, ExcMessage("Binary VTU decoding requires ZLIB."));
#endif

  std::vector<double> values;
  if (is_float32) {
    values.resize(raw.size() / sizeof(float));
    for (std::size_t i = 0; i < values.size(); ++i) {
      float v = 0.f;
      std::memcpy(&v, raw.data() + i * sizeof(float), sizeof(float));
      values[i] = static_cast<double>(v);
    }
  } else {
    values.resize(raw.size() / sizeof(double));
    std::memcpy(values.data(), raw.data(), raw.size());
  }
  return values;
}


/*
 * Read all <PointData> fields across every <Piece> in a VTU file and return
 * the ordered field names and global min/max values.
 */
VTUFields read_vtu_fields(const std::string &filename)
{
  std::ifstream file(filename);
  AssertThrow(file.good(), ExcMessage("Could not open " + filename));
  const std::string content((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());

  VTUFields result;
  std::size_t pos = 0;
  unsigned int n_pieces = 0;

  while (true) {
    const auto pd_open = content.find("<PointData", pos);
    if (pd_open == std::string::npos)
      break;
    const auto pd_start = content.find('>', pd_open);
    const auto pd_close = content.find("</PointData>", pd_start);

    std::vector<std::string> piece_names;
    for (std::size_t cur = pd_start + 1; cur < pd_close;) {
      const auto da_open = content.find("<DataArray", cur);
      if (da_open == std::string::npos || da_open >= pd_close)
        break;
      const auto da_end = content.find('>', da_open);
      const auto da_close = content.find("</DataArray>", da_end);

      const std::string tag = content.substr(da_open, da_end - da_open + 1);
      const auto name_pos = tag.find("Name=\"") + 6;
      const auto name_end = tag.find('"', name_pos);
      const std::string field = tag.substr(name_pos, name_end - name_pos);
      const std::string payload =
          content.substr(da_end + 1, da_close - da_end - 1);

      piece_names.push_back(field);
      auto &mm = result.minmax
                     .try_emplace(
                         field,
                         std::make_pair(std::numeric_limits<double>::max(),
                                        std::numeric_limits<double>::lowest()))
                     .first->second;
      for (const double v : decode_data_array(tag, payload)) {
        mm.first = std::min(mm.first, v);
        mm.second = std::max(mm.second, v);
      }
      cur = da_close + 12;
    }

    if (n_pieces++ == 0)
      result.names = piece_names;
    else
      AssertThrow(piece_names == result.names, ExcInternalError());

    pos = pd_close + 12;
  }

  AssertThrow(n_pieces > 0, ExcInternalError());
  return result;
}


ScalarHostVector<Number>
make_constant_field(const Interface::OfflineData<dim, Number> &offline_data,
                    const Number value)
{
  ScalarHostVector<Number> vec;
  vec.reinit(offline_data.scalar_partitioner());
  vec = value;
  return vec;
}


void print_fields(const std::string &label, const VTUFields &fields)
{
  std::cout << label << ":";
  for (const auto &name : fields.names) {
    const auto &[lo, hi] = fields.minmax.at(name);
    std::cout << " " << name << "=[" << std::fixed << std::setprecision(2) << lo
              << "," << hi << "]";
  }
  std::cout << "\n";
}


int main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv);

  const unsigned int rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

  auto run_case = [&](const std::string &base_name,
                      const std::string &output_quantities,
                      const auto &body) {
    {
      Simulation<dim, dim, Number, HyperbolicDescription, ParabolicDescription>
          simulation(MPI_COMM_WORLD);
      VTUOutput<dim, dim, Number> vtu_output(simulation);

      std::stringstream parameters;
      parameters << "subsection C - Discretization\n"
                 << "  set geometry        = rectangular domain\n"
                 << "  set mesh refinement = 2\n"
                 << "end\n"
                 << "subsection VTUOutput\n"
                 << "  set trigger           = every cycle\n"
                 << "  set output quantities = " << output_quantities << "\n"
                 << "end\n";
      ParameterAcceptor::initialize(parameters);

      TaskContext<Number> context;
      context.base_name = base_name;
      context.info = [](const std::string &) {};
      simulation.prepare(context);

      const auto &offline_data = simulation.offline_data();
      const auto &scalar_partitioner = offline_data.scalar_partitioner();
      auto &[U, Q, U_dynamic, Q_dynamic] = simulation.state_vector();
      U.reinit_with_scalar_partitioner(scalar_partitioner,
                                       SystemView::problem_dimension,
                                       TransferPolicy::implicit_transfers);
      Q.reinit_with_scalar_partitioner(scalar_partitioner,
                                       SystemView::n_precomputed_values,
                                       TransferPolicy::implicit_transfers);

      const auto U_view = U.view<SystemView::problem_dimension>();
      for (unsigned int i = 0; i < offline_data.n_locally_owned(); ++i) {
        typename SystemView::state_type U_i;
        U_i[0] = Number(2.);
        U_i[dim + 1] = Number(10.);
        U_view.write_tensor(U_i, i);
      }
      U_view.update_ghost_values();

      body(vtu_output, context, offline_data);
    }

    ParameterAcceptor::clear();
  };

  /*
   * Register two quantities ("custom_a" and composite "custom_b") and run a
   * single VTU output cycle for a given "output quantities" selection.
   */
  auto run_registered = [&](const std::string &label,
                            const std::string &base_name,
                            const std::string &output_quantities) {
    run_case(
        base_name,
        output_quantities,
        [&](auto &vtu_output, auto &context, const auto &offline_data) {
          unsigned int a_calls = 0;
          unsigned int b_calls = 0;

          vtu_output.register_quantity(
              "custom_a",
              [&](const TaskContext<Number> &, const StateVector<Number> &) {
                ++a_calls;
                return FieldList{
                    {"custom_a",
                     make_constant_field(offline_data, Number(3.5))}};
              });

          vtu_output.register_quantity(
              "custom_b",
              [&](const TaskContext<Number> &, const StateVector<Number> &) {
                ++b_calls;
                return FieldList{
                    {"b_1", make_constant_field(offline_data, Number(1.25))},
                    {"b_2", make_constant_field(offline_data, Number(-0.5))}};
              });

          vtu_output.prepare(context);
          vtu_output.execute(context);

          const int ierr = MPI_Barrier(MPI_COMM_WORLD);
          AssertThrowMPI(ierr);

          const std::string filename = base_name + "-solution_000000.vtu";
          if (rank == 0) {
            print_fields(label, read_vtu_fields(filename));
            std::cout << "  calls: a=" << a_calls << " b=" << b_calls << "\n";
            std::filesystem::remove(filename);
          }
        });
  };

  /* 1. Select one registered quantity alongside rho: */
  run_registered("select one", "vtu_one", "rho, custom_a");

  /* 2. Select only the multi-field registered quantity (no postprocessor): */
  run_registered("select composite only", "vtu_composite", "custom_b");

  /* 3. Register quantities, but request none of them in the input: */
  run_registered("select none", "vtu_none", "rho");

  /* 4. Unregistered / invalid quantity name throws during prepare(): */
  run_case(
      "vtu_invalid",
      "rho, not_registered",
      [&](auto &vtu_output, auto &context, const auto &offline_data) {
        vtu_output.register_quantity(
            "custom_a",
            [&](const TaskContext<Number> &, const StateVector<Number> &) {
              return FieldList{
                  {"custom_a", make_constant_field(offline_data, Number(1.))}};
            });

        bool threw = false;
        try {
          vtu_output.prepare(context);
        } catch (const dealii::ExceptionBase &) {
          threw = true;
        }

        if (rank == 0)
          std::cout << "invalid quantity threw: " << (threw ? "yes" : "no")
                    << "\n";
      });

  /* 5. PrepareCallback failure propagates from prepare(): */
  run_case("vtu_prepare_fail",
           "failing",
           [&](auto &vtu_output, auto &context, const auto &) {
             vtu_output.register_quantity(
                 "failing",
                 [](const TaskContext<Number> &, const StateVector<Number> &) {
                   return FieldList{};
                 },
                 [](const TaskContext<Number> &) {
                   AssertThrow(false, ExcMessage("precondition failed"));
                 });

             bool threw = false;
             try {
               vtu_output.prepare(context);
             } catch (const dealii::ExceptionBase &) {
               threw = true;
             }

             if (rank == 0)
               std::cout << "prepare failure threw: " << (threw ? "yes" : "no")
                         << "\n";
           });

  return 0;
}
