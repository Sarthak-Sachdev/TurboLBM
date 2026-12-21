#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../../common/m17a_support.hpp"
#include "../sim_core/m12b_rig.hpp"
#include "../modules_core/modules_root.hpp"

namespace turbolbm_m17a_l1 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

inline bool is_2d(const std::string& lat) { return lat == "d2q9"; }

struct Geo {
    std::string name;
    std::vector<std::uint8_t> wall;
};

inline std::size_t index_of(const std::array<std::uint32_t, 3>& n, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return x + static_cast<std::size_t>(n[0]) * (y + static_cast<std::size_t>(n[1]) * z);
}

inline std::vector<Geo> geometries(const std::string& lat, std::array<std::uint32_t, 3> n) {
    const std::size_t cells = static_cast<std::size_t>(n[0]) * n[1] * n[2];
    std::vector<Geo> out;
    {
        Geo g{"plane", std::vector<std::uint8_t>(cells, 0)};
        for (std::uint32_t z = 0; z < n[2]; ++z)
            for (std::uint32_t y = 0; y < n[1]; ++y) g.wall[index_of(n, 3, y, z)] = 1;
        out.push_back(std::move(g));
    }
    {
        Geo g{"first_and_last", std::vector<std::uint8_t>(cells, 0)};
        g.wall[index_of(n, 1, 0, 0)] = 1;
        g.wall[index_of(n, n[0] - 2, n[1] - 1, n[2] - 1)] = 1;
        out.push_back(std::move(g));
    }
    {
        Geo g{"single", std::vector<std::uint8_t>(cells, 1)};
        g.wall[index_of(n, n[0] / 2, n[1] / 3, n[2] / 4)] = 0;
        out.push_back(std::move(g));
    }
    {
        out.push_back(Geo{"none", std::vector<std::uint8_t>(cells, 0)});
    }
    {
        Geo g{"random", std::vector<std::uint8_t>(cells, 0)};
        std::mt19937 gen(20261118);
        for (std::size_t i = 0; i < cells; ++i) g.wall[i] = turbolbm_m09b::uniform(gen) < 0.15 ? 1 : 0;
        out.push_back(std::move(g));
    }
    (void)lat;
    return out;
}

inline std::vector<std::uint64_t> member_list(const std::string& lat, std::array<std::uint32_t, 3> n, const Geo& g) {
    const std::vector<std::array<int, 3>> offsets = turbolbm_m17a::neighbour_offsets(lat);
    std::vector<std::uint64_t> list;
    for (std::uint32_t z = 0; z < n[2]; ++z)
        for (std::uint32_t y = 0; y < n[1]; ++y)
            for (std::uint32_t x = 0; x < n[0]; ++x) {
                const std::size_t i = index_of(n, x, y, z);
                if (g.wall[i] != 0) continue;
                for (const auto& o : offsets)
                    if (g.wall[turbolbm_m17a::wrapped_index(n, static_cast<int>(x) + o[0], static_cast<int>(y) + o[1], static_cast<int>(z) + o[2])] != 0) {
                        list.push_back(i);
                        break;
                    }
            }
    return list;
}

struct Initial {
    std::vector<float> rho, u;
};
inline Initial random_initial(std::size_t cells, std::uint32_t dim, std::uint32_t seed) {
    Initial s;
    s.rho.resize(cells);
    s.u.resize(dim * cells);
    std::mt19937 gen(seed);
    for (std::size_t i = 0; i < cells; ++i) {
        s.rho[i] = static_cast<float>(1.0 + 0.01 * (2.0 * turbolbm_m09b::uniform(gen) - 1.0));
        for (std::uint32_t a = 0; a < dim; ++a) s.u[a * cells + i] = static_cast<float>(0.05 * (2.0 * turbolbm_m09b::uniform(gen) - 1.0));
    }
    return s;
}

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

class SparseRig {
public:
    SparseRig(const std::string& lat, std::array<std::uint32_t, 3> owned, bool copy, bool with_test_modules = true)
        : lat_(lat),
          owned_(owned),
          tmp_("l1"),
          reg_(make_registry(tmp_, with_test_modules, copy)),
          built_(sm::build_model(be::test_device(), reg_, turbolbm_m17a::config(lat, owned, modules(with_test_modules, copy)))),
          drv_(be::test_device(), built_, turbolbm_m12b::computed_schedule(reg_, built_), sm::DriverOptions{}) {}

    std::size_t cells() const { return static_cast<std::size_t>(owned_[0]) * owned_[1] * owned_[2]; }
    std::uint32_t dim() const { return is_2d(lat_) ? 2u : 3u; }
    const std::string& lattice() const { return lat_; }
    const std::array<std::uint32_t, 3>& owned() const { return owned_; }
    sm::Driver& driver() { return drv_; }
    const sm::BuiltModel& built() const { return built_; }

    void load(const Geo& g, const Initial& s) {
        const md::CelltypeLayout& layout = built_.registry.celltypes;
        const std::size_t w = md::elem_bytes(layout.elem());
        const std::uint32_t wall = layout.find("kind")->code("wall");
        std::vector<std::byte> ct(cells() * w);
        for (std::size_t n = 0; n < cells(); ++n) {
            const std::uint32_t word = g.wall[n] != 0 ? wall : 0u;
            std::memcpy(&ct[n * w], &word, w);
        }
        drv_.write_field("celltype", ct);
        drv_.write_field("rho", bytes_of(s.rho));
        drv_.write_field("u", bytes_of(s.u));
        if (built_.registry.fields.find("found") != nullptr) drv_.write_field("found", bytes_of(std::vector<float>(cells(), -1.0f)));
    }

private:
    static std::vector<std::string> modules(bool with_test_modules, bool copy) {
        std::vector<std::string> m;
        if (with_test_modules) m.push_back("test.sparse");
        if (with_test_modules && copy) m.push_back("test.sparse_copy");
        return m;
    }
    static md::ModuleRegistry make_registry(const turbolbm_m17a::TempTree& t, bool with_test_modules, bool copy) {
        md::ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        if (with_test_modules) turbolbm_m17a::add_test_modules(reg, t, true, copy, false);
        return reg;
    }

    std::string lat_;
    std::array<std::uint32_t, 3> owned_;
    turbolbm_m17a::TempTree tmp_;
    md::ModuleRegistry reg_;
    sm::BuiltModel built_;
    sm::Driver drv_;
};

}
