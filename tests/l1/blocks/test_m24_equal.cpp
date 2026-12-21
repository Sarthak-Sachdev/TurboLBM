#include <ostream>

#include <doctest/doctest.h>

#include <vector>

#include "blocks/blocks_rig.hpp"

using namespace turbolbm_m24;

namespace {

const std::vector<std::uint64_t> kTimes = {0, 1, 2, 20};

Case make(const char* lattice, U3 global, std::array<std::vector<std::uint32_t>, 3> cuts, md::WallMode mode, std::uint32_t seed) {
    Case c;
    c.lattice = lattice;
    c.global = global;
    c.cuts = std::move(cuts);
    c.mode = mode;
    c.seed = seed;
    return c;
}

constexpr md::WallMode kModes[2] = {md::WallMode::one_step, md::WallMode::implicit};

}

TEST_CASE("two blocks along x, D2Q9 (unequal 7 + 5), walls across the cut, both wall modes, body force") {
    for (const md::WallMode mode : kModes) {
        Case c = make("d2q9", {12, 9, 1}, {std::vector<std::uint32_t>{7}, {}, {}}, mode, 11);
        c.plane = true;
        run_case(c, kTimes);
    }
}

TEST_CASE("two blocks along x, D3Q19 (unequal 7 + 5), walls across the cut, both wall modes, body force") {
    for (const md::WallMode mode : kModes) {
        Case c = make("d3q19", {12, 6, 5}, {std::vector<std::uint32_t>{7}, {}, {}}, mode, 12);
        c.plane = true;
        run_case(c, kTimes);
    }
}

TEST_CASE("2 x 2 blocks, D2Q9 (unequal 5 + 4 by 3 + 4), corners of the cuts, both wall modes") {
    for (const md::WallMode mode : kModes) run_case(make("d2q9", {9, 7, 1}, {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{3}, {}}, mode, 13), kTimes);
}

TEST_CASE("2 x 2 x 2 blocks, D3Q19: unequal blocks in one_step, equal blocks in implicit") {
    run_case(make("d3q19", {9, 7, 7}, {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{3}, std::vector<std::uint32_t>{4}}, md::WallMode::one_step, 14), kTimes);
    run_case(make("d3q19", {8, 8, 8}, {std::vector<std::uint32_t>{4}, std::vector<std::uint32_t>{4}, std::vector<std::uint32_t>{4}}, md::WallMode::implicit, 15), kTimes);
}

TEST_CASE("2 x 2 x 2 edges and corners: D3Q27 on 9 x 8 x 7 with unequal cuts, walls on cut edges and corners") {
    Case c = make("d3q27", {9, 8, 7}, {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{3}, std::vector<std::uint32_t>{3}}, md::WallMode::one_step, 16);
    c.edge_pct = 50;
    run_case(c, {0, 15});
}

TEST_CASE("negative control: faces only (edge and corner messages skipped) differs from the single block") {
    const Case c = make("d2q9", {9, 7, 1}, {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{3}, {}}, md::WallMode::one_step, 13);
    Options o;
    o.fault = sm::ExchangeFault::faces_only;
    Pair p(c, o);
    p.start();
    std::size_t total = 0;
    for (const std::uint64_t t : {0u, 1u, 2u, 20u}) {
        p.advance_to(t);
        total += p.diff().total();
    }
    CHECK(total > 0);
}

TEST_CASE("(b): outer faces that are not periodic, wall-lined, 2 x 2 blocks, both wall modes") {
    for (const md::WallMode mode : kModes) {
        Case c = make("d2q9", {10, 8, 1}, {std::vector<std::uint32_t>{6}, std::vector<std::uint32_t>{3}, {}}, mode, 17);
        c.periodic = {false, false, true};
        run_case(c, kTimes);
    }
}

TEST_CASE("(b): D3Q19 with a non-periodic split axis, wall-lined") {
    Case c = make("d3q19", {8, 6, 5}, {std::vector<std::uint32_t>{5}, {}, {}}, md::WallMode::one_step, 18);
    c.periodic = {false, true, true};
    run_case(c, kTimes);
}

TEST_CASE("two blocks in two OpenCL contexts of the CPU device: the host orders pack, transfer and unpack, the result equals the single block") {
    const be::DeviceInfo info = be::test_device().info();
    std::unique_ptr<be::Device> a = be::Device::open(info);
    std::unique_ptr<be::Device> b = be::Device::open(info);
    for (const md::WallMode mode : kModes) {
        Case c = make("d2q9", {12, 9, 1}, {std::vector<std::uint32_t>{7}, {}, {}}, mode, 19);
        c.plane = true;
        Options o;
        o.devices = {a.get(), b.get()};
        o.device_of_block = {0, 1};
        run_case(c, kTimes, o);
    }
}
