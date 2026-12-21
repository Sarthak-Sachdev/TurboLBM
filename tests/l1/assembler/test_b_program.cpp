#include <doctest/doctest.h>

#include <cmath>
#include <cstring>

#include "harness_b.hpp"

using namespace turbolbm_test_b;
using namespace turbolbm::model;

namespace {

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

float as_float(std::uint32_t w) {
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

struct Result {
    std::vector<std::uint32_t> a, b, rho, u;
    bool sentinels = false;
};

Result snapshot(Sim& sim) {
    Result r;
    r.a = sim.words("pop_a");
    r.b = sim.words("pop_b");
    r.rho = sim.words("rho");
    r.u = sim.words("u");
    r.sentinels = sim.sentinels_intact();
    return r;
}

Result run_case(Options o, const WallFn& wall, const std::function<void(ModelConfig&)>& configure, const std::string& kernel,
                std::uint32_t steps, std::uint32_t wg, bool* folded_out = nullptr) {
    auto s = make_setup(o);
    configure(s->cfg);
    Built b = build_setup(*s);
    if (folded_out != nullptr) *folded_out = !contains(b.src.text, "p_omega");
    Sim sim(*s, b, wall);
    const auto before = sim.words("pop_a");
    sim.run(kernel, steps, wg);
    Result r = snapshot(sim);
    CHECK(r.a != before);
    return r;
}

}

TEST_CASE("injected syntax error: the build error names module, file and line") {
    Options o;
    o.patch = [](Module& m) {
        if (m.name != "collision.srt") return;
        std::string& t = m.fragment_text.at("srt_collide.clh");
        std::vector<std::string> lines;
        std::size_t b = 0;
        while (b < t.size()) {
            const auto e = t.find('\n', b);
            lines.push_back(t.substr(b, e == std::string::npos ? std::string::npos : e - b));
            if (e == std::string::npos) break;
            b = e + 1;
        }
        REQUIRE(lines.size() > 3u);
        lines[2] = "    const float cu = turbolbm_injected_error;";
        std::string out;
        for (const auto& l : lines) out += l + "\n";
        t = out;
    };
    auto s = make_setup(o);
    s->cfg.params["omega"] = ParamValue{{1.5}, false};
    std::string what;
    bool thrown = false;
    try {
        static_cast<void>(build_setup(*s));
    } catch (const be::BuildError& e) {
        thrown = true;
        what = e.what();
    }
    REQUIRE(thrown);
    CHECK(contains(what, "collision.srt, srt_collide.clh:3"));
    CHECK(contains(what, "turbolbm_injected_error"));
}

TEST_CASE("fold bit identical: a folded relaxation rate gives the unfolded populations") {
    Options o;
    o.owned = {16, 8, 8};
    const WallFn wall = walls_y(0, 7);
    auto configure = [](bool fold) {
        return [fold](ModelConfig& c) {
            c.params["omega"] = ParamValue{{1.7}, fold};
            c.params["body_force"] = ParamValue{{1e-5, 0.0, 0.0}, false};
        };
    };
    bool folded = false, unfolded_flag = false;
    const Result a = run_case(o, wall, configure(false), "fused_main_lean", 20, 8, &unfolded_flag);
    const Result b = run_case(o, wall, configure(true), "fused_main_lean", 20, 8, &folded);
    CHECK_FALSE(unfolded_flag);
    CHECK(folded);
    CHECK(a.a == b.a);
    CHECK(a.b == b.b);
    CHECK(a.sentinels);
    CHECK(b.sentinels);
}

TEST_CASE("shapes identical and sentinel: linear and grid3d, work groups 8 and 32") {
    const WallFn wall = walls_scattered();
    auto configure = [](ModelConfig& c) {
        c.params["omega"] = ParamValue{{1.4}, false};
        c.params["body_force"] = ParamValue{{2e-5, 0.0, 1e-5}, false};
    };
    Options o;
    o.owned = {13, 7, 5};
    o.shape = LaunchShape::linear;
    const Result ref = run_case(o, wall, configure, "fused_main_writing", 20, 8);
    CHECK(ref.sentinels);
    bool any_written = false;
    for (const std::uint32_t w : ref.rho) any_written = any_written || w != kUnset;
    CHECK(any_written);

    struct V {
        LaunchShape shape;
        std::uint32_t wg;
    };
    for (const V v : {V{LaunchShape::linear, 32}, V{LaunchShape::grid3d, 8}, V{LaunchShape::grid3d, 32}}) {
        INFO("shape " << (v.shape == LaunchShape::linear ? "linear" : "grid3d") << " work group " << v.wg);
        Options p = o;
        p.shape = v.shape;
        const Result r = run_case(p, wall, configure, "fused_main_writing", 20, v.wg);
        CHECK(r.a == ref.a);
        CHECK(r.b == ref.b);
        CHECK(r.rho == ref.rho);
        CHECK(r.u == ref.u);
        CHECK(r.sentinels);
    }
}

TEST_CASE("halo padding identical: padded owned layers equal the unsplit block with wall layers") {
    const WallFn wall = walls_x(0, 7);
    auto configure = [](ModelConfig& c) {
        c.params["omega"] = ParamValue{{1.6}, false};
        c.params["body_force"] = ParamValue{{5e-5, 0.0, 0.0}, false};
    };
    Options a;
    a.owned = {8, 6, 6};
    Options b;
    b.owned = {6, 6, 6};
    b.split = {true, false, false};
    b.halo = 1;
    REQUIRE((BlockGeometry{a.owned, a.split, a.halo}.padded() == BlockGeometry{b.owned, b.split, b.halo}.padded()));

    const Result ra = run_case(a, wall, configure, "fused_main_writing", 20, 8);
    const Result rb = run_case(b, wall, configure, "fused_main_writing", 20, 8);
    CHECK(ra.sentinels);
    CHECK(rb.sentinels);

    const std::size_t np = 8u * 6u * 6u;
    REQUIRE(ra.a.size() == 19u * np);
    REQUIRE(rb.a.size() == 19u * np);
    std::size_t compared = 0;
    bool pops_equal = true, rho_equal = true, u_equal = true;
    for (std::uint32_t z = 0; z < 6; ++z)
        for (std::uint32_t y = 0; y < 6; ++y)
            for (std::uint32_t x = 1; x <= 6; ++x) {
                const std::size_t n = x + 8u * (y + 6u * z);
                for (std::size_t k = 0; k < 19; ++k) {
                    pops_equal = pops_equal && ra.a[k * np + n] == rb.a[k * np + n] && ra.b[k * np + n] == rb.b[k * np + n];
                }
                rho_equal = rho_equal && ra.rho[n] == rb.rho[n];
                for (std::size_t c = 0; c < 3; ++c) u_equal = u_equal && ra.u[c * np + n] == rb.u[c * np + n];
                ++compared;
            }
    CHECK(compared == 6u * 6u * 6u);
    CHECK(pops_equal);
    CHECK(rho_equal);
    CHECK(u_equal);
    bool ghosts_kept = true;
    for (std::uint32_t z = 0; z < 6; ++z)
        for (std::uint32_t y = 0; y < 6; ++y)
            for (const std::uint32_t x : {0u, 7u}) {
                const std::size_t n = x + 8u * (y + 6u * z);
                for (std::size_t k = 0; k < 19; ++k) {
                    float f = init_pop(static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(k));
                    std::uint32_t w;
                    std::memcpy(&w, &f, 4);
                    ghosts_kept = ghosts_kept && rb.a[k * np + n] == w && rb.b[k * np + n] == w;
                }
                ghosts_kept = ghosts_kept && rb.rho[n] == kUnset;
            }
    CHECK(ghosts_kept);
    CHECK(ra.rho[1 + 8u * (1 + 6u * 1)] != kUnset);
}

TEST_CASE("lean writing populations: the flavours give bit-identical populations, writing fills fluid cells only") {
    Options o;
    o.owned = {12, 8, 6};
    const WallFn wall = walls_scattered();
    auto s = make_setup(o);
    s->cfg.params["omega"] = ParamValue{{1.5}, false};
    s->cfg.params["body_force"] = ParamValue{{1e-5, 2e-5, 0.0}, false};
    Built b = build_setup(*s);

    Sim lean(*s, b, wall);
    lean.run("fused_main_lean", 20, 8);
    const Result rl = snapshot(lean);
    Sim writing(*s, b, wall);
    writing.run("fused_main_writing", 20, 8);
    const Result rw = snapshot(writing);

    CHECK(rl.a == rw.a);
    CHECK(rl.b == rw.b);
    CHECK(rl.sentinels);
    CHECK(rw.sentinels);

    bool lean_untouched = true;
    for (const std::uint32_t w : rl.rho) lean_untouched = lean_untouched && w == kUnset;
    for (const std::uint32_t w : rl.u) lean_untouched = lean_untouched && w == kUnset;
    CHECK(lean_untouched);

    const std::size_t np = writing.cells();
    bool fluid_ok = true, wall_ok = true;
    std::size_t fluid = 0, walls = 0;
    for (std::size_t n = 0; n < np; ++n) {
        if (writing.is_wall(n)) {
            ++walls;
            wall_ok = wall_ok && rw.rho[n] == kUnset;
            for (std::size_t c = 0; c < 3; ++c) wall_ok = wall_ok && rw.u[c * np + n] == kUnset;
        } else {
            ++fluid;
            fluid_ok = fluid_ok && rw.rho[n] != kUnset && std::isfinite(as_float(rw.rho[n])) && std::fabs(as_float(rw.rho[n]) - 1.0f) < 0.5f;
            for (std::size_t c = 0; c < 3; ++c) {
                const std::uint32_t w = rw.u[c * np + n];
                fluid_ok = fluid_ok && w != kUnset && std::isfinite(as_float(w));
            }
        }
    }
    CHECK(fluid > 0u);
    CHECK(walls > 0u);
    CHECK(fluid_ok);
    CHECK(wall_ok);
}
