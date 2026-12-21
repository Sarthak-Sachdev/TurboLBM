#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <optional>
#include <vector>

#include "blocks_reduce/m25_rig.hpp"

using namespace turbolbm_m25;

namespace {

using Cuts = std::array<std::vector<std::uint32_t>, 3>;

m24::Case make(const char* lattice, m24::U3 global, Cuts cuts, md::WallMode mode, std::uint32_t seed) {
    m24::Case c;
    c.lattice = lattice;
    c.global = global;
    c.cuts = std::move(cuts);
    c.mode = mode;
    c.seed = seed;
    return c;
}

turbolbm::Fixed128 fixed_sum(const std::vector<float>& v, int s) {
    turbolbm::Fixed128 sum;
    for (const float x : v) {
        const std::optional<std::int64_t> iv = turbolbm::to_fixed(static_cast<double>(x), s);
        REQUIRE(iv.has_value());
        sum.add(*iv);
    }
    return sum;
}

void run_sums(const m24::Case& c, const std::vector<std::uint64_t>& times, bool ghost_control) {
    INFO(c.label());
    md::ModelConfig cfg = m24::model_config(c);
    cfg.modules.push_back("observe.sums");
    Rig r(cfg, c.partition());
    const m24::Global g = m24::make_global(c);
    r.write("celltype", m24::words_of(r.single->built.registry, g.wall));
    r.write("rho", turbolbm_m09b::bytes_of(g.rho));
    r.write("u", turbolbm_m09b::bytes_of(g.u));
    r.setup();
    std::uint64_t fluid = 0;
    for (const std::uint8_t w : g.wall) fluid += w == 0 ? 1u : 0u;
    REQUIRE(fluid > 0);
    REQUIRE(fluid < g.wall.size());

    const std::vector<sm::ExactScale> scales = {sm::ExactScale{}, sm::ExactScale{std::ldexp(1.0, -5), std::nullopt}, sm::ExactScale{std::nullopt, 40}};
    for (const std::uint64_t t : times) {
        r.advance_to(t);
        INFO("t = " << t);
        for (const sm::ExactScale& sc : scales) {
            const sm::IncomingSums a = r.single->drv.sum_incoming("f", sc);
            const sm::IncomingSums b = r.group->sum_incoming("f", sc);
            CHECK(same_sums(a, b));
            CHECK(b.cells == fluid);
            CHECK(b.step == t);
        }
        if (ghost_control) {
            const sm::IncomingSums a = r.single->drv.sum_incoming("f");
            CHECK(!(a.mass_raw == turbolbm::Fixed128{}));
            CHECK(fixed_sum(r.group->incoming("f"), a.s) == a.mass_raw);
            constexpr int kS = 50;
            turbolbm::Fixed128 padded, owned;
            for (std::size_t b = 0; b < r.group->size(); ++b) padded += fixed_sum(turbolbm_m09b::floats_of(r.group->driver(b).read_field("rho")), kS);
            owned += fixed_sum(turbolbm_m09b::floats_of(r.group->read_field("rho")), kS);
            CHECK(!(padded == owned));
        }
    }
}

constexpr md::WallMode kOne = md::WallMode::one_step, kImp = md::WallMode::implicit;
const std::vector<std::uint64_t> kTimes = {0, 6};

}

TEST_CASE("sums over blocks: D3Q19 on 1 block (a group of one) and 2 blocks, unequal") {
    for (const md::WallMode mode : {kOne, kImp}) {
        run_sums(make("d3q19", {12, 10, 8}, {}, mode, 21), kTimes, false);
        run_sums(make("d3q19", {12, 10, 8}, {std::vector<std::uint32_t>{7}, {}, {}}, mode, 22), kTimes, true);
    }
}

TEST_CASE("sums over blocks: D3Q19 on 2 x 2 blocks, unequal") {
    for (const md::WallMode mode : {kOne, kImp}) run_sums(make("d3q19", {12, 10, 8}, {std::vector<std::uint32_t>{7}, std::vector<std::uint32_t>{4}, {}}, mode, 23), kTimes, true);
}

TEST_CASE("sums over blocks: D3Q19 on 2 x 2 x 2 blocks, unequal in one_step, equal in implicit") {
    run_sums(make("d3q19", {12, 10, 8}, {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{6}, std::vector<std::uint32_t>{3}}, kOne, 24), kTimes, true);
    run_sums(make("d3q19", {12, 10, 8}, {std::vector<std::uint32_t>{6}, std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{4}}, kImp, 25), kTimes, true);
}

TEST_CASE("sums over blocks: D2Q9 on 2 x 2 blocks, unequal, both wall modes (momentum z is 0 in 2D)") {
    for (const md::WallMode mode : {kOne, kImp}) run_sums(make("d2q9", {24, 20, 1}, {std::vector<std::uint32_t>{13}, std::vector<std::uint32_t>{8}, {}}, mode, 26), kTimes, true);
}
