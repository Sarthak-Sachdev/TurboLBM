#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../../common/draws.hpp"
#include "../modules_core/m08_output.hpp"
#include "../modules_core/modules_root.hpp"
#include "backend/backend.hpp"
#include "base/exact_sum.hpp"
#include "l1_device.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/schedule.hpp"

namespace turbolbm_m09b {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

inline md::ModelConfig core_config(std::array<std::uint32_t, 3> owned, md::Elem storage = md::Elem::f32, md::WallMode wall = md::WallMode::one_step,
                                   md::F16sVariant variant = md::F16sVariant::software, bool force = true) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt"};
    if (force) cfg.modules.push_back("force.uniform");
    cfg.modules.push_back("output.fields");
    cfg.storage["f"] = storage;
    cfg.wall = wall;
    cfg.f16s = variant;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{owned, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.7}, false};
    return cfg;
}

struct State {
    std::vector<std::uint32_t> celltype;
    std::vector<float> rho, u;
    explicit State(std::size_t cells) : celltype(cells, 0u), rho(cells, 1.0f), u(3 * cells, 0.0f) {}
};

inline std::vector<std::byte> bytes_of(const std::vector<float>& v) {
    std::vector<std::byte> b(v.size() * sizeof(float));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
inline std::vector<float> floats_of(const std::vector<std::byte>& b) {
    std::vector<float> v(b.size() / sizeof(float));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}
inline std::uint32_t bits_of(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline std::uint32_t wall_code(const sm::BuiltModel& m) { return m.registry.celltypes.find("kind")->code("wall"); }

inline void load_state(sm::Driver& d, const sm::BuiltModel& m, const State& s) {
    const std::size_t w = md::elem_bytes(m.registry.celltypes.elem());
    std::vector<std::byte> ct(s.celltype.size() * w);
    for (std::size_t n = 0; n < s.celltype.size(); ++n) std::memcpy(&ct[n * w], &s.celltype[n], w);
    d.write_field("celltype", ct);
    d.write_field("rho", bytes_of(s.rho));
    d.write_field("u", bytes_of(s.u));
}

using turbolbm_draws::normal;
using turbolbm_draws::shuffle;
using turbolbm_draws::uniform;

inline bool env_is_one(const char* name) {
    std::string v;
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, name) == 0 && env != nullptr) {
        v = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv(name)) v = env;
#endif
    return v == "1";
}

using FluidSum = turbolbm::Fixed128;
inline FluidSum fluid_sum(const std::vector<float>& incoming, const State& s) {
    const std::size_t n_cells = s.celltype.size();
    FluidSum sum;
    for (std::size_t k = 0; k < incoming.size() / n_cells; ++k)
        for (std::size_t n = 0; n < n_cells; ++n)
            if (s.celltype[n] == 0u) {
                const std::optional<std::int64_t> v = turbolbm::to_fixed(static_cast<double>(incoming[k * n_cells + n]), 62);
                if (!v) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "fluid_sum: a contribution is larger than the bound 1 or not finite");
                sum.add(*v);
            }
    return sum;
}
inline double exact_value(const FluidSum& a) { return a.to_double(62); }
inline double exact_minus(const FluidSum& a, const FluidSum& b) {
    FluidSum d = a;
    d += -b;
    return d.to_double(62);
}

class Csv17 {
public:
    explicit Csv17(std::vector<std::string> columns) : columns_(std::move(columns)) {}
    void row(const std::vector<double>& v) { rows_.push_back(v); }
    void write(const std::filesystem::path& path) const {
        std::ofstream out(path);
        for (std::size_t i = 0; i < columns_.size(); ++i) out << (i ? "," : "") << columns_[i];
        out << "\n";
        out.precision(17);
        for (const auto& r : rows_) {
            for (std::size_t i = 0; i < r.size(); ++i) out << (i ? "," : "") << r[i];
            out << "\n";
        }
    }

private:
    std::vector<std::string> columns_;
    std::vector<std::vector<double>> rows_;
};

}
