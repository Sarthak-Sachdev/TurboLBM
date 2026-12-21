#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "diag_rig.hpp"

using namespace turbolbm_m35a;

namespace {

bool throws_invalid(auto&& fn) {
    try {
        fn();
    } catch (const turbolbm::Error& e) {
        return e.kind() == turbolbm::ErrorKind::InvalidArgument;
    }
    return false;
}

}

TEST_CASE("reduce: exact sum, sum of squares, min and max of a random vector field over the whole box equal the host, bit for bit") {
    Rig r(true);
    r.drv.setup();
    const std::vector<float> force = floats(r.drv.read("force_static"));
    REQUIRE(force.size() == 3 * kCells);
    const double bound = 1e-5;
    const int s = turbolbm::exact_scale(bound), s_sq = turbolbm::exact_scale(bound * bound);
    const sm::ReduceResult d = r.drv.reduce("force_static", whole(), kAllKinds, sm::ExactScale{bound, std::nullopt});
    CHECK(d.count == kCells);
    CHECK(d.step == 0);
    check_same(d, host_reduce(r, force, 3, whole(), kAllKinds, s, s_sq), 3, s, s_sq);
    for (std::uint32_t c = 0; c < 3; ++c) {
        CHECK(d.min[c] < 0.0f);
        CHECK(d.max[c] > 0.0f);
    }

    const sm::ReduceResult d2 = r.drv.reduce("force_static", whole(), kAllKinds, sm::ExactScale{std::nullopt, s});
    CHECK(d2.s == s);
    for (std::uint32_t c = 0; c < 3; ++c) CHECK(d2.sum_raw[c] == d.sum_raw[c]);

    const std::vector<float> rho = floats(r.drv.read("rho"));
    const sm::ReduceResult dr = r.drv.reduce("rho", whole(), kAllKinds, sm::ExactScale{2.0, std::nullopt});
    const int s_rho = turbolbm::exact_scale(2.0), s_rho_sq = turbolbm::exact_scale(4.0);
    check_same(dr, host_reduce(r, rho, 1, whole(), kAllKinds, s_rho, s_rho_sq), 1, s_rho, s_rho_sq);
}

TEST_CASE("reduce: kind masks and boxes select exactly; an empty mask gives count 0 (negative control); a box of one cell gives that cell") {
    Rig r(true);
    r.drv.setup();
    const std::vector<float> force = floats(r.drv.read("force_static"));
    const double bound = 1e-5;
    const int s = turbolbm::exact_scale(bound), s_sq = turbolbm::exact_scale(bound * bound);
    const sm::ExactScale scale{bound, std::nullopt};

    struct Mask { std::uint32_t bits; std::uint64_t cells; };
    const Mask masks[] = {{r.bit("wall"), 96}, {r.bit("moving_wall"), 96}, {r.bit("fluid"), 768}, {r.bit("wall") | r.bit("moving_wall"), 192}, {r.bit("wall") | r.bit("moving_wall") | r.bit("fluid"), 960}};
    for (const Mask& m : masks) {
        INFO("mask " << m.bits);
        const sm::ReduceResult d = r.drv.reduce("force_static", whole(), m.bits, scale);
        CHECK(d.count == m.cells);
        check_same(d, host_reduce(r, force, 3, whole(), m.bits, s, s_sq), 3, s, s_sq);
    }

    const sm::ReduceResult none = r.drv.reduce("force_static", whole(), 0u, scale);
    CHECK(none.count == 0);
    REQUIRE(none.sum_raw.size() == 3);
    for (std::uint32_t c = 0; c < 3; ++c) {
        CHECK(none.sum_raw[c] == turbolbm::Fixed128{});
        CHECK(none.sum_sq_raw[c] == turbolbm::Fixed128{});
        CHECK(none.sum[c] == 0.0);
    }
    CHECK(r.drv.reduce("force_static", whole(), r.bit("pressure"), scale).count == 0);

    const sm::Box boxes[] = {{{2, 1, 3}, {9, 8, 6}}, {{0, 0, 0}, {12, 1, 8}}, {{0, 0, 0}, {1, 10, 8}}, {{0, 0, 7}, {12, 10, 8}}, {{3, 2, 1}, {4, 9, 2}}};
    for (const sm::Box& b : boxes) {
        INFO("box " << b.lo[0] << ' ' << b.lo[1] << ' ' << b.lo[2] << " to " << b.hi[0] << ' ' << b.hi[1] << ' ' << b.hi[2]);
        for (const std::uint32_t bits : {kAllKinds, r.bit("fluid"), r.bit("wall") | r.bit("moving_wall")}) {
            const HostReduce h = host_reduce(r, force, 3, b, bits, s, s_sq);
            check_same(r.drv.reduce("force_static", b, bits, scale), h, 3, s, s_sq);
        }
    }

    for (const std::array<std::uint32_t, 3> p : {std::array<std::uint32_t, 3>{5, 4, 3}, std::array<std::uint32_t, 3>{0, 0, 0}, std::array<std::uint32_t, 3>{11, 9, 7}}) {
        const sm::Box one{{p[0], p[1], p[2]}, {p[0] + 1, p[1] + 1, p[2] + 1}};
        const sm::ReduceResult d = r.drv.reduce("force_static", one, kAllKinds, scale);
        CHECK(d.count == 1);
        REQUIRE(d.min.size() == 3);
        for (std::uint32_t c = 0; c < 3; ++c) {
            const float v = at(force, c, p[0], p[1], p[2]);
            CHECK(d.min[c] == v);
            CHECK(d.max[c] == v);
            CHECK(d.sum[c] == static_cast<double>(v));
        }
        check_same(d, host_reduce(r, force, 3, one, kAllKinds, s, s_sq), 3, s, s_sq);
    }
    {
        const sm::Box one{{5, 4, 3}, {6, 5, 4}};
        CHECK(r.drv.reduce("force_static", one, r.bit("wall"), scale).count == 0);
        CHECK(r.drv.reduce("force_static", one, r.bit("fluid"), scale).count == 1);
    }
    CHECK(r.drv.reduce("force_static", sm::Box{{2, 2, 2}, {2, 5, 5}}, kAllKinds, scale).count == 0);
}

TEST_CASE("reduce: after run(5) without a consumer, the reduction of u is the reduction of read(u) at 5 (fields brought to the present time first)") {
    Rig r;
    r.drv.setup();
    r.drv.run(5);
    REQUIRE(r.drv.step() == 5);
    const double bound = 1.0;
    const int s = turbolbm::exact_scale(bound), s_sq = turbolbm::exact_scale(bound * bound);
    const sm::ReduceResult du = r.drv.reduce("u", whole(), kAllKinds, sm::ExactScale{bound, std::nullopt});
    CHECK(du.step == 5);
    CHECK(r.drv.valid_time("u").value_or(999) == 5);
    const std::vector<float> u = floats(r.drv.read("u"));
    CHECK(r.drv.step() == 5);
    check_same(du, host_reduce(r, u, 3, whole(), kAllKinds, s, s_sq), 3, s, s_sq);
    CHECK(du.max[0] > 0.0f);

    const std::vector<float> rho = floats(r.drv.read("rho"));
    const sm::Box b{{1, 1, 1}, {11, 9, 7}};
    const sm::ReduceResult dr = r.drv.reduce("rho", b, r.bit("fluid"), sm::ExactScale{2.0, std::nullopt});
    check_same(dr, host_reduce(r, rho, 1, b, r.bit("fluid"), turbolbm::exact_scale(2.0), turbolbm::exact_scale(4.0)), 1, turbolbm::exact_scale(2.0), turbolbm::exact_scale(4.0));

    Rig q;
    q.drv.setup();
    q.drv.run(5);
    const std::vector<float> uq = floats(q.drv.read("u"));
    CHECK(uq == u);
    check_same(q.drv.reduce("u", whole(), kAllKinds, sm::ExactScale{bound, std::nullopt}), host_reduce(q, uq, 3, whole(), kAllKinds, s, s_sq), 3, s, s_sq);
}

TEST_CASE("reduce: refusals leave the driver usable (unknown field, population field, box outside the block)") {
    Rig r(true);
    r.drv.setup();
    const sm::ExactScale scale{1e-5, std::nullopt};
    CHECK(throws_invalid([&] { (void)r.drv.reduce("no_such_field", whole(), kAllKinds, scale); }));
    CHECK(throws_invalid([&] { (void)r.drv.reduce("f", whole(), kAllKinds, scale); }));
    CHECK(throws_invalid([&] { (void)r.drv.reduce("force_static", sm::Box{{0, 0, 0}, {13, 10, 8}}, kAllKinds, scale); }));
    CHECK(throws_invalid([&] { (void)r.drv.reduce("force_static", sm::Box{{5, 0, 0}, {4, 10, 8}}, kAllKinds, scale); }));
    CHECK(r.drv.reduce("force_static", whole(), kAllKinds, scale).count == kCells);
}
