#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "blocks_rig.hpp"

using namespace turbolbm_m26;

namespace {

constexpr md::WallMode kModes[2] = {md::WallMode::one_step, md::WallMode::implicit};

constexpr std::array<bool, 3> kPeriodic{true, true, true}, kLined{false, false, false}, kMixed{true, false, false};

Case make(const char* lattice, U3 global, std::array<std::vector<std::uint32_t>, 3> cuts, md::WallMode mode, std::array<bool, 3> periodic, std::uint32_t seed) {
    Case c;
    c.lattice = lattice;
    c.global = global;
    c.cuts = std::move(cuts);
    c.mode = mode;
    c.periodic = periodic;
    if (c.dim() == 2) c.periodic[2] = true;
    c.seed = seed;
    return c;
}

void with_boundaries(Case& c) {
    c.moving = true;
    c.pressure = c.mode == md::WallMode::one_step;
    c.pin_cut = true;
    c.moving_pct = 30;
    c.pressure_pct = 40;
}

const std::array<std::vector<std::uint32_t>, 3> kCuts2d{std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{6}, {}};
const std::array<std::vector<std::uint32_t>, 3> kCuts3d{std::vector<std::uint32_t>{4}, std::vector<std::uint32_t>{3}, std::vector<std::uint32_t>{3}};

}

TEST_CASE("D2Q9 two blocks along x (5 + 7), 12 % walls and 30 % on the cut layers and the seam, both wall modes") {
    for (const md::WallMode mode : kModes) {
        Case c = make("d2q9", {12, 10, 1}, {std::vector<std::uint32_t>{5}, {}, {}}, mode, kPeriodic, 101);
        c.layer_pct = 30;
        run_case(c, {0, 1, 2, 40});
    }
}

TEST_CASE("D2Q9 2 x 2 unequal blocks, walls on cut planes and corners, moving walls and pressure cells on the cuts, periodic, wall-lined and mixed faces, both wall modes, body force") {
    for (const md::WallMode mode : kModes)
        for (const std::array<bool, 3> faces : {kPeriodic, kLined, kMixed}) {
            Case c = make("d2q9", {12, 10, 1}, kCuts2d, mode, faces, 102);
            with_boundaries(c);
            run_case(c, {0, 1, 40});
        }
}

TEST_CASE("D3Q19 four blocks 2 x 2 x 1 (cuts 4 / 3, z wraps by arithmetic), moving walls and pressure cells on the cuts, periodic and mixed faces, both wall modes, body force") {
    for (const md::WallMode mode : kModes)
        for (const std::array<bool, 3> faces : {kPeriodic, kMixed}) {
            Case c = make("d3q19", {8, 7, 6}, {std::vector<std::uint32_t>{4}, std::vector<std::uint32_t>{3}, {}}, mode, faces, 103);
            with_boundaries(c);
            run_case(c, {0, 40});
        }
}

TEST_CASE("D3Q19 eight blocks 2 x 2 x 2 (cuts 4 / 3 / 3), walls on cut edges and corners, periodic and wall-lined faces, both wall modes, body force") {
    for (const md::WallMode mode : kModes)
        for (const std::array<bool, 3> faces : {kPeriodic, kLined}) run_case(make("d3q19", {8, 7, 6}, kCuts3d, mode, faces, 104), {0, 40});
}

TEST_CASE("D3Q19 f16s eight blocks, periodic, one_step: the pack moves raw storage bits") {
    Case c = make("d3q19", {8, 7, 6}, kCuts3d, md::WallMode::one_step, kPeriodic, 105);
    c.storage = md::Elem::f16s;
    run_case(c, {40});
}

TEST_CASE("D3Q15 and D3Q27 eight blocks, periodic and wall-lined faces, both wall modes" * doctest::test_suite("matrix")) {
    for (const char* lattice : {"d3q15", "d3q27"})
        for (const md::WallMode mode : kModes)
            for (const std::array<bool, 3> faces : {kPeriodic, kLined}) run_case(make(lattice, {8, 7, 6}, kCuts3d, mode, faces, 106), {40});
}

TEST_CASE("D3Q19 with subgrid.smagorinsky eight blocks, periodic, one_step, body force" * doctest::test_suite("matrix")) {
    Case c = make("d3q19", {8, 7, 6}, kCuts3d, md::WallMode::one_step, kPeriodic, 107);
    c.les = true;
    run_case(c, {40});
}

TEST_CASE("conversions on the cut layers, D2Q9 2 x 2 and D3Q19 2 x 2 x 2, periodic and wall-lined faces, both wall modes, equal to the single block at every step") {
    for (const md::WallMode mode : kModes)
        for (const std::array<bool, 3> faces : {kPeriodic, kLined}) {
            Case c2 = make("d2q9", {12, 10, 1}, kCuts2d, mode, faces, 108);
            c2.layer_pct = 45;
            c2.edge_pct = 55;
            CHECK(run_conversions(c2, {}, true) == 0);
            CHECK(run_conversions(make("d3q19", {8, 7, 6}, kCuts3d, mode, faces, 109), {}, true) == 0);
        }
}

TEST_CASE("extra partition A: D2Q9 with a one-cell block (cuts x = 1, y = 4 of 9 x 8), periodic, both wall modes: one global cell appears twice in the storage of the thin block") {
    for (const md::WallMode mode : kModes) run_case(make("d2q9", {9, 8, 1}, {std::vector<std::uint32_t>{1}, std::vector<std::uint32_t>{4}, {}}, mode, kPeriodic, 111), {0, 1, 2, 40});
}

TEST_CASE("extra partition B: three unequal blocks along one axis (D2Q9 cuts x = 2, 7 of 11 x 8; D3Q19 cuts x = 3, 8 of 10 x 6 x 5), periodic and wall-lined faces, both wall modes") {
    for (const md::WallMode mode : kModes)
        for (const std::array<bool, 3> faces : {kPeriodic, kLined}) {
            run_case(make("d2q9", {11, 8, 1}, {std::vector<std::uint32_t>{2, 7}, {}, {}}, mode, faces, 112), {0, 1, 40});
            run_case(make("d3q19", {10, 6, 5}, {std::vector<std::uint32_t>{3, 8}, {}, {}}, mode, faces, 113), {0, 40});
        }
}

TEST_CASE("extra partition C: non-periodic x split into three with a one-cell middle block (D2Q9 cuts x = 4, 5 of 10 x 8), y periodic, both wall modes") {
    for (const md::WallMode mode : kModes) run_case(make("d2q9", {10, 8, 1}, {std::vector<std::uint32_t>{4, 5}, {}, {}}, mode, {false, true, true}, 114), {0, 1, 2, 40});
}

namespace {

bool same_force(const sm::ForceResult& a, const sm::ForceResult& b) {
    if (a.links != b.links || a.step != b.step || a.s_force != b.s_force || a.s_torque != b.s_torque) return false;
    for (std::size_t i = 0; i < 12; ++i)
        if (!(a.raw[i] == b.raw[i])) return false;
    return std::memcmp(a.force.data(), b.force.data(), sizeof(a.force)) == 0 && std::memcmp(a.torque.data(), b.torque.data(), sizeof(a.torque)) == 0 &&
           std::memcmp(a.force_rel.data(), b.force_rel.data(), sizeof(a.force_rel)) == 0 && std::memcmp(a.torque_rel.data(), b.torque_rel.data(), sizeof(a.torque_rel)) == 0;
}

void run_force_row(Case c, unsigned steps) {
    c.bodies = true;
    c.layer_pct = c.edge_pct = c.body_pct = 0;
    INFO(c.label());
    Pair p(c);
    p.start();
    std::set<std::uint32_t> owners;
    for (const std::uint64_t n : p.s.body_cells) {
        const std::uint32_t x = static_cast<std::uint32_t>(n % c.global[0]), y = static_cast<std::uint32_t>((n / c.global[0]) % c.global[1]);
        const std::uint32_t z = static_cast<std::uint32_t>(n / (static_cast<std::uint64_t>(c.global[0]) * c.global[1]));
        owners.insert(p.group->partition().owner({x, y, z}));
    }
    REQUIRE(owners.size() >= 2);
    sm::ForceBody body;
    body.id = 1;
    const std::vector<sm::ForceBody> bodies{body};
    std::uint64_t links = 0;
    for (unsigned T = 0; T <= steps; ++T) {
        INFO("T = " << T);
        if (T > 0) p.advance(1);
        const std::vector<sm::ForceResult> a = p.ref->drv.forces("f", bodies), b = p.group->forces("f", bodies);
        REQUIRE(a.size() == 1);
        REQUIRE(b.size() == 1);
        links = a[0].links;
        CHECK(same_force(a[0], b[0]));
    }
    CHECK(links > 0);
    check_equal(p, {}, true);
}

}

TEST_CASE("force row: a body crossing the cuts, BlockGroup::forces equals the single block bit for bit at every step (D2Q9 both wall modes, D3Q19 one_step)") {
    for (const md::WallMode mode : kModes) {
        Case c = make("d2q9", {12, 10, 1}, kCuts2d, mode, kPeriodic, 115);
        c.body_lo = {3, 3, 0};
        c.body_hi = {8, 8, 1};
        run_force_row(c, 20);
    }
    Case c = make("d3q19", {8, 7, 6}, kCuts3d, md::WallMode::one_step, kPeriodic, 116);
    c.body_lo = {2, 2, 2};
    c.body_hi = {6, 5, 4};
    run_force_row(c, 10);
}

namespace {

void check_host_sum(const sm::IncomingSums& sums, const HostMass& host) {
    CHECK(sums.cells == host.cells);
    CHECK(sums.s == 62);
    CHECK(sums.mass_raw == host.sum);
}

}

TEST_CASE("D3Q19 one_step 32 x 16 x 16 TRT, two blocks on two devices, T1 across contexts, 200 steps" * doctest::test_suite("devices2")) {
    DeviceSet ds = select_devices();
    if (!ds.ok()) {
        MESSAGE("row 10 skipped: " << ds.reason << " (set TURBOLBM_TEST_DEVICES to two device names, for example \"RTX 5050,cpu\")");
        return;
    }
    Case c = make("d3q19", {32, 16, 16}, {std::vector<std::uint32_t>{16}, {}, {}}, md::WallMode::one_step, {true, false, false}, 110);
    c.coll = m13::Coll::trt;
    c.omega = 1.0 / 0.6;
    c.body_force = {1e-5, 0.0, 0.0};
    c.quiet = true;
    c.sums = true;
    c.layer_pct = c.edge_pct = c.body_pct = 5;
    Pair p(c, {}, {ds.ptrs[0], ds.ptrs[1]}, {0, 1}, ds.ptrs[0]);
    p.start();

    const std::string desc = p.group->describe();
    const auto line_of = [&](const std::string& prefix) {
        const std::size_t at = desc.find(prefix);
        return at == std::string::npos ? std::string() : desc.substr(at, desc.find('\n', at) - at);
    };
    for (std::size_t i = 0; i < 2; ++i) {
        const std::string line = line_of("block " + std::to_string(i) + ":");
        INFO("device " << i << " = " << ds.ptrs[i]->info().name << "; describe line: " << line);
        CHECK(line.find("device " + std::to_string(i)) != std::string::npos);
    }
    CHECK(desc.find("T1") != std::string::npos);

    const sm::IncomingSums s0 = p.group->sum_incoming("f");
    check_host_sum(s0, host_mass(p.s, p.group->incoming("f")));
    p.advance(199);
    p.writing_step();
    const sm::IncomingSums s1 = p.group->sum_incoming("f");
    check_host_sum(s1, host_mass(p.s, p.group->incoming("f")));
    const auto mass = [](const sm::IncomingSums& v) { return static_cast<double>(v.cells) + v.mass_raw.to_double(v.s); };
    const double mass_change = std::abs(mass(s1) - mass(s0)) / mass(s0);
    CHECK(mass_change < 2.0e-6);

    const std::vector<float> rg = turbolbm_m09b::floats_of(p.group->read_field("rho")), rr = turbolbm_m09b::floats_of(p.ref->drv.read_field("rho"));
    const std::vector<float> ug = turbolbm_m09b::floats_of(p.group->read_field("u")), ur = turbolbm_m09b::floats_of(p.ref->drv.read_field("u"));
    const std::size_t N = c.cells();
    REQUIRE(rg.size() == N);
    REQUIRE(ug.size() == 3 * N);
    double max_drho = 0.0, du2 = 0.0, u2 = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        if (p.s.kind[n] != static_cast<std::uint8_t>(Kind::fluid)) continue;
        max_drho = std::max(max_drho, std::abs(static_cast<double>(rg[n]) - static_cast<double>(rr[n])));
        for (std::size_t a = 0; a < 3; ++a) {
            const double d = static_cast<double>(ug[a * N + n]) - static_cast<double>(ur[a * N + n]);
            du2 += d * d;
            u2 += static_cast<double>(ur[a * N + n]) * static_cast<double>(ur[a * N + n]);
        }
    }
    REQUIRE(u2 > 0.0);
    const double rel_du = std::sqrt(du2 / u2);
    std::printf("[m26 row 10] devices: 0 = %s | 1 = %s; mass change %.3e; max |drho| %.3e; ||du||/||u|| %.3e; bit identical: %s\n", ds.ptrs[0]->info().name.c_str(), ds.ptrs[1]->info().name.c_str(), mass_change, max_drho, rel_du,
                (max_drho == 0.0 && rel_du == 0.0) ? "yes" : "no");
    CHECK(max_drho <= 1e-5);
    CHECK(rel_du <= 1e-5);
}
