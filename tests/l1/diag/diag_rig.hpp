#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "base/exact_sum.hpp"
#include "fields/fields_rig.hpp"

namespace turbolbm_m35a {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
using turbolbm_m32::kBox;
using turbolbm_m32::kCells;
using turbolbm_m32::cell;

inline md::ModelConfig config() {
    md::ModelConfig cfg = turbolbm_m32::config();
    cfg.modules.push_back("observe.reduce");
    cfg.modules.push_back("observe.probes");
    return cfg;
}

struct Rig {
    sm::BuiltModel built;
    sm::Driver drv;
    explicit Rig(bool random_force_field = false)
        : built(sm::build_model(be::test_device(), turbolbm_m32::registry(), config())),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(turbolbm_m32::registry(), built), turbolbm_m32::Rig::options(sm::ReadPolicy::automatic)) {
        turbolbm_m09b::load_state(drv, built, turbolbm_m32::state(built, true, 0.05f));
        if (random_force_field) drv.write_field("force_static", turbolbm_m09b::bytes_of(turbolbm_m32::random_force()));
    }
    std::uint32_t code(const char* name) const { return built.registry.celltypes.find("kind")->code(name); }
    std::uint32_t bit(const char* name) const { return 1u << code(name); }
    std::uint32_t kind_of(std::uint32_t, std::uint32_t j, std::uint32_t) const { return j == 0 ? code("wall") : j == 9 ? code("moving_wall") : code("fluid"); }
};

inline std::vector<float> floats(const std::vector<std::byte>& b) { return turbolbm_m09b::floats_of(b); }

struct HostReduce {
    std::uint64_t count = 0;
    std::vector<turbolbm::Fixed128> sum, sum_sq;
    std::vector<float> min, max;
};
template <class KindFn, class IndexFn>
HostReduce host_reduce_with(const std::vector<float>& field, std::uint32_t components, const sm::Box& box, std::uint32_t mask, int s, int s_sq, KindFn kind_of, IndexFn index_of) {
    HostReduce h;
    h.sum.assign(components, turbolbm::Fixed128{});
    h.sum_sq.assign(components, turbolbm::Fixed128{});
    h.min.assign(components, std::numeric_limits<float>::infinity());
    h.max.assign(components, -std::numeric_limits<float>::infinity());
    for (std::uint32_t k = box.lo[2]; k < box.hi[2]; ++k)
        for (std::uint32_t j = box.lo[1]; j < box.hi[1]; ++j)
            for (std::uint32_t i = box.lo[0]; i < box.hi[0]; ++i) {
                if (((mask >> kind_of(i, j, k)) & 1u) == 0u) continue;
                ++h.count;
                for (std::uint32_t c = 0; c < components; ++c) {
                    const float v = field[index_of(c, i, j, k)];
                    const float sq = v * v;
                    const auto q = turbolbm::to_fixed(static_cast<double>(v), s);
                    const auto q2 = turbolbm::to_fixed(static_cast<double>(sq), s_sq);
                    REQUIRE(q.has_value());
                    REQUIRE(q2.has_value());
                    h.sum[c].add(*q);
                    h.sum_sq[c].add(*q2);
                    h.min[c] = std::min(h.min[c], v);
                    h.max[c] = std::max(h.max[c], v);
                }
            }
    return h;
}
inline HostReduce host_reduce(const Rig& r, const std::vector<float>& field, std::uint32_t components, const sm::Box& box, std::uint32_t mask, int s, int s_sq) {
    REQUIRE(field.size() == components * kCells);
    return host_reduce_with(field, components, box, mask, s, s_sq, [&](std::uint32_t i, std::uint32_t j, std::uint32_t k) { return r.kind_of(i, j, k); },
                            [](std::uint32_t c, std::uint32_t i, std::uint32_t j, std::uint32_t k) { return c * kCells + cell(i, j, k); });
}

inline void check_same(const sm::ReduceResult& d, const HostReduce& h, std::uint32_t components, int s, int s_sq) {
    CHECK(d.components == components);
    CHECK(d.s == s);
    CHECK(d.s_sq == s_sq);
    CHECK(d.count == h.count);
    REQUIRE(d.sum_raw.size() == components);
    REQUIRE(d.sum_sq_raw.size() == components);
    REQUIRE(d.sum.size() == components);
    REQUIRE(d.sum_sq.size() == components);
    for (std::uint32_t c = 0; c < components; ++c) {
        CHECK(d.sum_raw[c] == h.sum[c]);
        CHECK(d.sum_sq_raw[c] == h.sum_sq[c]);
        const double hs = h.sum[c].to_double(s), hq = h.sum_sq[c].to_double(s_sq);
        CHECK(std::memcmp(&d.sum[c], &hs, sizeof(double)) == 0);
        CHECK(std::memcmp(&d.sum_sq[c], &hq, sizeof(double)) == 0);
        if (h.count > 0) {
            REQUIRE(d.min.size() == components);
            REQUIRE(d.max.size() == components);
            CHECK(d.min[c] == h.min[c]);
            CHECK(d.max[c] == h.max[c]);
        }
    }
}

inline constexpr std::uint32_t kAllKinds = 0xFFFFFFFFu;

inline sm::Box whole() { return sm::Box{{0, 0, 0}, {kBox[0], kBox[1], kBox[2]}}; }

inline float at(const std::vector<float>& f, std::uint32_t c, std::uint32_t i, std::uint32_t j, std::uint32_t k) { return f[c * kCells + cell(i, j, k)]; }

}
