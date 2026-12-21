#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend.hpp"
#include "base/util.hpp"
#include "sim/bench/internal.hpp"
#include "sim/bench/m114.hpp"
#include "sim/core/driver.hpp"

namespace turbolbm::sim::bench::detail {

double omega_of(const RunExtras&);
std::string geometry_text(const Geometry&);

Json device_json(const backend::DeviceInfo&);
Json transfers_json(const backend::TransferStats&);
bool same(const backend::TransferStats&, const backend::TransferStats&);
bool is_nvidia(const backend::DeviceInfo&);
std::string busy_reason(const backend::DeviceInfo&, const std::string& smi, std::uint64_t need_bytes, std::uint32_t looks, std::optional<std::uint64_t>& free_bytes, std::string& free_source);
std::map<std::string, std::string> extras_kv(const Options&);
std::array<std::uint32_t, 3> resolve_box(const RunExtras&, std::uint32_t size);

QuietInput observe_quiet(const std::string& smi, bool nvidia);
QuietInput quiet_input_from_json(const Json& samples);
std::string refused_kind_of(const std::string& reason);

struct GeometryState {
    std::array<std::uint32_t, 3> box{};
    std::vector<std::uint32_t> words;
    std::vector<float> rho;
    std::vector<float> u;
    std::vector<std::uint64_t> body_cells;
    std::vector<std::uint32_t> body_ids;
    std::uint64_t wall_cells = 0;
    std::uint64_t cells() const { return static_cast<std::uint64_t>(box[0]) * box[1] * box[2]; }
};
GeometryState make_geometry_state(const BuiltModel&, const RunExtras&, std::array<std::uint32_t, 3> box, std::string_view walls);
std::uint32_t kind_code(const BuiltModel&, const char* name);
void load_geometry(Driver&, const BuiltModel&, const GeometryState&);
std::vector<ForceBody> geometry_bodies(const Geometry&, const std::string& select, std::array<std::uint32_t, 3> box);
std::size_t add_series(Driver&, const RunExtras&, std::array<std::uint32_t, 3> box);

BuiltModel build_ext(backend::Device&, const model::ModuleRegistry&, const model::ModelConfig&, const RunExtras&, bool unmemoised = false);
Schedule schedule_ext(const BuiltModel&, const model::ModuleRegistry&, const RunExtras&);

}
