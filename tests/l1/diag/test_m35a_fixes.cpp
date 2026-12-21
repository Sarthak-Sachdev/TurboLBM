#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "diag_rig.hpp"
#include "sim/core/blocks.hpp"

using namespace turbolbm_m35a;

namespace {

struct Thrown {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string what;
};
template <class F>
Thrown catch_error(F&& f) {
    Thrown t;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        t.thrown = true;
        t.kind = e.kind();
        t.what = e.what();
        INFO("message: " << t.what);
    }
    return t;
}
bool has(const Thrown& t, const char* text) { return t.what.find(text) != std::string::npos; }

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0); }

md::ModelConfig config_no_kind() {
    md::ModelConfig cfg = turbolbm_m32::config();
    std::vector<std::string> mods;
    for (const std::string& m : cfg.modules)
        if (m != "boundary.wall" && m != "boundary.moving_wall") mods.push_back(m);
    mods.push_back("observe.reduce");
    mods.push_back("observe.probes");
    cfg.modules = mods;
    return cfg;
}

constexpr std::array<std::uint32_t, 3> kOwned{8, 6, 4};
constexpr std::uint32_t kGx = 16;
struct HaloRig {
    std::unique_ptr<sm::BlockGroup> group;
    std::vector<float> force;
    HaloRig() {
        sm::BlockGroupConfig cfg;
        cfg.model = config();
        cfg.partition.global = {kGx, kOwned[1], kOwned[2]};
        cfg.partition.cuts = {std::vector<std::uint32_t>{8}, {}, {}};
        cfg.partition.periodic = {true, true, true};
        cfg.partition.halo = 1;
        be::Device* devs[] = {&be::test_device()};
        group = std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs, 1), turbolbm_m32::registry(), cfg);
        const std::size_t n = static_cast<std::size_t>(kGx) * kOwned[1] * kOwned[2];
        std::mt19937 gen(20261120);
        force.resize(3 * n);
        for (float& x : force) x = static_cast<float>(1e-5 * (2.0 * turbolbm_m09b::uniform(gen) - 1.0));
        const std::size_t w = md::elem_bytes(group->model(0).registry.celltypes.elem());
        group->write_field("celltype", std::vector<std::byte>(n * w, std::byte{0}));
        group->write_field("rho", turbolbm_m09b::bytes_of(std::vector<float>(n, 1.0f)));
        group->write_field("u", turbolbm_m09b::bytes_of(std::vector<float>(3 * n, 0.0f)));
        group->write_field("force_static", turbolbm_m09b::bytes_of(force));
        group->setup();
    }
    sm::Driver& drv() { return group->driver(1); }
    float value(std::uint32_t c, std::uint32_t i, std::uint32_t j, std::uint32_t k) const { return force[static_cast<std::size_t>(c) * kGx * kOwned[1] * kOwned[2] + (8 + i) + static_cast<std::size_t>(kGx) * (j + static_cast<std::size_t>(kOwned[1]) * k)]; }
    std::size_t owned_linear(std::uint32_t i, std::uint32_t j, std::uint32_t k) const { return i + static_cast<std::size_t>(kOwned[0]) * (j + static_cast<std::size_t>(kOwned[1]) * k); }
};

std::vector<std::byte> force_with(std::size_t index, float value) {
    std::vector<float> f = turbolbm_m32::random_force();
    f[index] = value;
    return turbolbm_m09b::bytes_of(f);
}

}

TEST_CASE("reduce on a model without a kind group: every cell has kind code 0, the program builds and rho equals the host reference") {
    sm::BuiltModel built = sm::build_model(be::test_device(), turbolbm_m32::registry(), config_no_kind());
    sm::Driver drv(be::test_device(), built, turbolbm_m12b::computed_schedule(turbolbm_m32::registry(), built), turbolbm_m32::Rig::options(sm::ReadPolicy::automatic));
    drv.write_field("rho", turbolbm_m09b::bytes_of(std::vector<float>(kCells, 1.0f)));
    drv.write_field("u", turbolbm_m09b::bytes_of(std::vector<float>(3 * kCells, 0.0f)));
    drv.write_field("force_static", turbolbm_m09b::bytes_of(turbolbm_m32::random_force()));
    drv.setup();
    drv.run(5);
    const std::vector<float> rho = floats(drv.read("rho"));
    const int s = turbolbm::exact_scale(2.0), s_sq = turbolbm::exact_scale(4.0);
    const auto host = [&](const std::vector<float>& f, std::uint32_t comps, const sm::Box& b, std::uint32_t mask, int ss, int sq) {
        return host_reduce_with(f, comps, b, mask, ss, sq, [](std::uint32_t, std::uint32_t, std::uint32_t) { return 0u; },
                                [](std::uint32_t c, std::uint32_t i, std::uint32_t j, std::uint32_t k) { return c * kCells + cell(i, j, k); });
    };
    const sm::ReduceResult d = drv.reduce("rho", whole(), 1u, sm::ExactScale{2.0, std::nullopt});
    CHECK(d.count == kCells);
    check_same(d, host(rho, 1, whole(), 1u, s, s_sq), 1, s, s_sq);
    CHECK(drv.reduce("rho", whole(), kAllKinds, sm::ExactScale{2.0, std::nullopt}).count == kCells);
    CHECK(drv.reduce("rho", whole(), 2u, sm::ExactScale{2.0, std::nullopt}).count == 0);
    const std::vector<float> force = floats(drv.read("force_static"));
    const sm::Box b{{2, 1, 3}, {9, 8, 6}};
    const int sf = turbolbm::exact_scale(1e-5), sf_sq = turbolbm::exact_scale(1e-10);
    check_same(drv.reduce("force_static", b, 1u, sm::ExactScale{1e-5, std::nullopt}), host(force, 3, b, 1u, sf, sf_sq), 3, sf, sf_sq);
}

TEST_CASE("reduce without a bound and without a scale is refused naming its requirement code and asking for a bound") {
    Rig r(true);
    r.drv.setup();
    const Thrown t = catch_error([&] { (void)r.drv.reduce("rho", whole(), kAllKinds, sm::ExactScale{}); });
    CHECK(t.thrown);
    CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    CHECK(has(t, "ARCH-33"));
    CHECK(has(t, "bound"));
    MESSAGE("refusal text: " << t.what);
    CHECK(r.drv.reduce("rho", whole(), kAllKinds, sm::ExactScale{2.0, std::nullopt}).count == kCells);
}

TEST_CASE("reduce on a block with a halo: sum, squares, min, max and count over the owned cells equal the host") {
    HaloRig r;
    std::vector<float> owned(3 * kOwned[0] * kOwned[1] * kOwned[2]);
    for (std::uint32_t c = 0; c < 3; ++c)
        for (std::uint32_t k = 0; k < kOwned[2]; ++k)
            for (std::uint32_t j = 0; j < kOwned[1]; ++j)
                for (std::uint32_t i = 0; i < kOwned[0]; ++i) owned[c * kOwned[0] * kOwned[1] * kOwned[2] + r.owned_linear(i, j, k)] = r.value(c, i, j, k);
    const double bound = 1e-5;
    const int s = turbolbm::exact_scale(bound), s_sq = turbolbm::exact_scale(bound * bound);
    const auto host = [&](const sm::Box& b) {
        return host_reduce_with(owned, 3, b, kAllKinds, s, s_sq, [](std::uint32_t, std::uint32_t, std::uint32_t) { return 0u; },
                                [&](std::uint32_t c, std::uint32_t i, std::uint32_t j, std::uint32_t k) { return c * kOwned[0] * kOwned[1] * kOwned[2] + r.owned_linear(i, j, k); });
    };
    const sm::Box whole_owned{{0, 0, 0}, {kOwned[0], kOwned[1], kOwned[2]}};
    const sm::ReduceResult d = r.drv().reduce("force_static", whole_owned, kAllKinds, sm::ExactScale{bound, std::nullopt});
    CHECK(d.count == 8u * 6u * 4u);
    check_same(d, host(whole_owned), 3, s, s_sq);
    for (const sm::Box& b : {sm::Box{{0, 0, 0}, {1, 6, 4}}, sm::Box{{7, 0, 0}, {8, 6, 4}}, sm::Box{{0, 2, 1}, {1, 3, 2}}, sm::Box{{3, 1, 1}, {6, 5, 3}}}) {
        INFO("box " << b.lo[0] << ' ' << b.lo[1] << ' ' << b.lo[2] << " to " << b.hi[0] << ' ' << b.hi[1] << ' ' << b.hi[2]);
        check_same(r.drv().reduce("force_static", b, kAllKinds, sm::ExactScale{bound, std::nullopt}), host(b), 3, s, s_sq);
    }
    CHECK(catch_error([&] { (void)r.drv().reduce("force_static", sm::Box{{0, 0, 0}, {kOwned[0] + 1, kOwned[1], kOwned[2]}}, kAllKinds, sm::ExactScale{bound, std::nullopt}); }).thrown);
}

TEST_CASE("probes on a block with a halo: the values at owned cells (linear owned index) equal the global values (run through the group)" * doctest::skip()) {
    HaloRig r;
    const std::vector<std::array<std::uint32_t, 3>> pts{{0, 0, 0}, {7, 5, 3}, {3, 2, 1}, {0, 3, 2}, {7, 0, 1}};
    sm::ProbeSeries ps;
    ps.field = "force_static";
    for (const auto& p : pts) ps.cells.push_back(r.owned_linear(p[0], p[1], p[2]));
    ps.start = 1;
    ps.every = 2;
    ps.flush = 2;
    const std::size_t id = r.drv().add_probe_series(ps);
    r.group->run(5, "lean");
    std::vector<float> expected;
    for (const auto& p : pts)
        for (std::uint32_t c = 0; c < 3; ++c) expected.push_back(r.value(c, p[0], p[1], p[2]));
    const std::vector<sm::ProbeSample> got = r.drv().take_probe_series(id);
    REQUIRE(got.size() == 3);
    for (std::size_t k = 0; k < got.size(); ++k) {
        CHECK(got[k].step == 1 + 2 * k);
        CHECK(same_bits(got[k].values, expected));
    }
}

TEST_CASE("probes across restore: samples before and after the restore are all returned in sampling order, repeated times included") {
    for (const bool take_between : {false, true}) {
        INFO("take between restore and the first pass: " << take_between);
        Rig r;
        r.drv.setup();
        sm::ProbeSeries ps;
        ps.field = "u";
        for (const auto& p : std::vector<std::array<std::uint32_t, 3>>{{5, 4, 3}, {1, 1, 1}, {6, 9, 2}}) ps.cells.push_back(cell(p[0], p[1], p[2]));
        ps.start = 3;
        ps.every = 3;
        ps.flush = 4;
        const std::size_t id = r.drv.add_probe_series(ps);
        r.drv.run(6);
        const sm::RawState st = r.drv.raw_state();
        r.drv.run(6);
        std::vector<sm::ProbeSample> first;
        if (take_between) first = r.drv.take_probe_series(id);
        r.drv.restore(st);
        CHECK(r.drv.step() == 6);
        r.drv.run(6);
        std::vector<sm::ProbeSample> all = r.drv.take_probe_series(id);
        all.insert(all.begin(), first.begin(), first.end());
        {
            std::string got;
            for (const auto& a : all) got += std::to_string(a.step) + " ";
            INFO("steps returned: " << got);
            REQUIRE(all.size() == 6);
        }
        const std::uint64_t steps[] = {3, 6, 9, 12, 9, 12};
        for (std::size_t k = 0; k < 6; ++k) CHECK(all[k].step == steps[k]);
        CHECK(same_bits(all[4].values, all[2].values));
        CHECK(same_bits(all[5].values, all[3].values));
        CHECK(!same_bits(all[2].values, all[3].values));
    }
}

TEST_CASE("probes across a second setup(): the samples before it are kept, the new run samples again from time 0") {
    Rig r;
    r.drv.setup();
    sm::ProbeSeries ps;
    ps.field = "u";
    ps.cells = {cell(5, 4, 3), cell(1, 1, 1)};
    ps.start = 3;
    ps.every = 3;
    ps.flush = 4;
    const std::size_t id = r.drv.add_probe_series(ps);
    r.drv.run(6);
    r.drv.setup();
    CHECK(r.drv.step() == 0);
    r.drv.run(6);
    const std::vector<sm::ProbeSample> all = r.drv.take_probe_series(id);
    REQUIRE(all.size() == 4);
    const std::uint64_t steps[] = {3, 6, 3, 6};
    for (std::size_t k = 0; k < 4; ++k) CHECK(all[k].step == steps[k]);
}

TEST_CASE("reduce meets a NaN or a value above the bound: refused with the reduction message, the driver stays usable") {
    for (const bool nan : {true, false}) {
        INFO("nan: " << nan);
        Rig r(true);
        r.drv.setup();
        const double bound = 1e-5;
        const std::size_t index = 1 * kCells + cell(5, 4, 3);
        r.drv.write_field("force_static", force_with(index, nan ? std::numeric_limits<float>::quiet_NaN() : 1.0f));
        const Thrown t = catch_error([&] { (void)r.drv.reduce("force_static", whole(), kAllKinds, sm::ExactScale{bound, std::nullopt}); });
        CHECK(t.thrown);
        CHECK(has(t, "ARCH-33"));
        const sm::ReduceResult ok_box = r.drv.reduce("force_static", sm::Box{{0, 0, 0}, {5, 10, 8}}, kAllKinds, sm::ExactScale{bound, std::nullopt});
        CHECK(ok_box.count == 5u * 10u * 8u);
        CHECK(r.drv.reduce("rho", whole(), kAllKinds, sm::ExactScale{2.0, std::nullopt}).count == kCells);
        r.drv.write_field("force_static", turbolbm_m09b::bytes_of(turbolbm_m32::random_force()));
        CHECK(r.drv.reduce("force_static", whole(), kAllKinds, sm::ExactScale{bound, std::nullopt}).count == kCells);
        r.drv.run(1);
        CHECK(r.drv.step() == 1);
    }
}
