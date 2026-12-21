#pragma once

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "base/exact_sum.hpp"
#include "blocks/blocks_rig.hpp"
#include "domain/partition.hpp"
#include "observe/force_rig.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/driver.hpp"

namespace turbolbm_m25 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace dm = turbolbm::domain;
namespace m24 = turbolbm_m24;
namespace f19 = turbolbm_m19b;

class Rig {
public:
    md::ModelConfig cfg;
    std::unique_ptr<m24::Single> single;
    std::unique_ptr<sm::BlockGroup> group;
    std::uint64_t t = 0;

    Rig(const md::ModelConfig& c, const dm::PartitionSpec& part, sm::GeometryFault fault = sm::GeometryFault::none) : cfg(c), single(std::make_unique<m24::Single>(c)) {
        std::vector<be::Device*> devs{&be::test_device()};
        sm::BlockGroupConfig bc;
        bc.model = c;
        bc.partition = part;
        bc.driver.geometry_fault = fault;
        group = std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
    }
    void write(const char* name, const std::vector<std::byte>& bytes) {
        single->drv.write_field(name, bytes);
        group->write_field(name, bytes);
    }
    void setup() {
        single->drv.setup();
        group->setup();
        t = 0;
    }
    void advance(std::uint64_t n) {
        if (n == 0) return;
        single->drv.run(n, "lean");
        group->run(n, "lean");
        t += n;
        REQUIRE(single->drv.step() == t);
        REQUIRE(group->step() == t);
    }
    void advance_to(std::uint64_t target) {
        REQUIRE(target >= t);
        advance(target - t);
    }
};

inline bool same_sums(const sm::IncomingSums& a, const sm::IncomingSums& b) {
    return a.step == b.step && a.cells == b.cells && a.s == b.s && a.mass_raw == b.mass_raw && a.momentum_raw[0] == b.momentum_raw[0] && a.momentum_raw[1] == b.momentum_raw[1] &&
           a.momentum_raw[2] == b.momentum_raw[2];
}

inline bool same_raw(const sm::ForceResult& a, const sm::ForceResult& b) {
    if (a.links != b.links || a.step != b.step) return false;
    for (std::size_t k = 0; k < 12; ++k)
        if (!(a.raw[k] == b.raw[k])) return false;
    return true;
}
inline bool same_force(const sm::ForceResult& a, const sm::ForceResult& b) {
    bool eq = same_raw(a, b) && a.s_force == b.s_force && a.s_torque == b.s_torque && a.R == b.R;
    for (std::size_t k = 0; k < 3; ++k) eq = eq && a.force[k] == b.force[k] && a.torque[k] == b.torque[k] && a.force_rel[k] == b.force_rel[k] && a.torque_rel[k] == b.torque_rel[k];
    return eq;
}
inline bool same_torque_raw(const sm::ForceResult& a, const sm::ForceResult& b) {
    for (std::size_t k : {3u, 4u, 5u, 9u, 10u, 11u})
        if (!(a.raw[k] == b.raw[k])) return false;
    return true;
}
inline bool same_force_raw(const sm::ForceResult& a, const sm::ForceResult& b) {
    for (std::size_t k : {0u, 1u, 2u, 6u, 7u, 8u})
        if (!(a.raw[k] == b.raw[k])) return false;
    return true;
}

inline std::vector<std::byte> words_from_codes(const md::ModelRegistry& reg, const std::vector<std::uint32_t>& codes) {
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    std::vector<std::byte> out(codes.size() * w);
    for (std::size_t n = 0; n < codes.size(); ++n) std::memcpy(&out[n * w], &codes[n], w);
    return out;
}

}
