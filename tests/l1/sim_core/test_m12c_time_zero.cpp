#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "m12c_rig.hpp"
#include "model/lattice/lattice.hpp"

using namespace turbolbm_m12c;
using turbolbm_m12b::config16;
using turbolbm_m12b::nonzero;
using turbolbm_m12b::random_walled_16;

namespace {

std::vector<std::size_t> interior_fluid(const State& s) {
    constexpr int N = 16;
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    std::vector<std::size_t> cells;
    for (int z = 0; z < N; ++z)
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                bool clean = s.celltype[static_cast<std::size_t>(x + N * (y + N * z))] == 0u;
                for (int k = 0; k < lat.q && clean; ++k) {
                    const int xn = (x + lat.c[static_cast<std::size_t>(k)][0] + N) % N, yn = (y + lat.c[static_cast<std::size_t>(k)][1] + N) % N,
                              zn = (z + lat.c[static_cast<std::size_t>(k)][2] + N) % N;
                    clean = s.celltype[static_cast<std::size_t>(xn + N * (yn + N * zn))] == 0u;
                }
                if (clean) cells.push_back(static_cast<std::size_t>(x + N * (y + N * z)));
            }
    return cells;
}

}

TEST_CASE("fields at t = 0") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    struct Case { md::Elem storage; md::WallMode wall; };
    const Case cases[] = {{md::Elem::f32, md::WallMode::one_step}, {md::Elem::f32, md::WallMode::implicit},
                          {md::Elem::f16s, md::WallMode::one_step}, {md::Elem::f16s, md::WallMode::implicit}};
    for (const Case& c : cases) {
        INFO("storage " << (c.storage == md::Elem::f32 ? "f32" : "f16s software") << ", wall mode " << (c.wall == md::WallMode::one_step ? "one_step" : "implicit"));
        const md::ModelConfig cfg = config16(c.storage, c.wall);

        Rig a(reg, cfg);
        a.drv.setup();
        CHECK(a.drv.step() == 0);
        CHECK(vtime(a.drv, "rho") == 0);
        CHECK(vtime(a.drv, "u") == 0);
        const std::vector<std::byte> rho_a = a.drv.read_field("rho");
        const std::vector<std::byte> u_a = a.drv.read_field("u");
        CHECK(vtime(a.drv, "rho") == 0);

        Rig b(reg, cfg);
        b.drv.setup();
        b.drv.run(1, "writing");
        const std::vector<std::byte> rho_b = b.drv.read_field("rho");
        const std::vector<std::byte> u_b = b.drv.read_field("u");
        CHECK(vtime(b.drv, "rho") == 0);
        CHECK(nonzero(rho_a) > 0);
        CHECK(nonzero(u_a) > 0);
        CHECK(differing(rho_a, rho_b) == 0);
        CHECK(differing(u_a, u_b) == 0);

        const sm::RunStats st0 = a.drv.finish();
        (void)st0;
        const std::vector<std::byte> rho_r = a.drv.read("rho");
        CHECK(differing(rho_a, rho_r) == 0);
        CHECK(a.drv.finish().moments_passes == 0);
    }
}

TEST_CASE("fields at t = 0 are the initial fields: f32 without force, derived per-cell tolerance, fluid cells without a wall neighbour") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    turbolbm_m08::Csv csv({"wall_mode", "cell", "rho_initial", "rho_device", "rho_tol", "ux_initial", "ux_device", "ux_tol", "uy_initial", "uy_device", "uy_tol", "uz_initial", "uz_device", "uz_tol"});
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO("wall mode " << (wall == md::WallMode::one_step ? "one_step" : "implicit"));
        const md::ModelConfig cfg = turbolbm_m09b::core_config({16, 16, 16}, md::Elem::f32, wall, md::F16sVariant::software, false);
        Rig r(reg, cfg);
        const State s = random_walled_16(r.built);
        r.drv.setup();
        const std::vector<float> rho = floats_of(r.drv.read_field("rho"));
        const std::vector<float> u = floats_of(r.drv.read_field("u"));
        constexpr std::size_t n_cells = 16u * 16u * 16u;
        REQUIRE(rho.size() == n_cells);
        REQUIRE(u.size() == 3 * n_cells);
        const std::vector<std::size_t> cells = interior_fluid(s);
        REQUIRE(cells.size() > 200);
        const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
        const double eps = std::ldexp(1.0, -24);
        const double q = static_cast<double>(lat.q);
        double worst_ratio = 0.0, worst_diff = 0.0;
        for (const std::size_t n : cells) {
            const double rho0 = s.rho[n];
            const double up[3] = {s.u[n], s.u[n_cells + n], s.u[2 * n_cells + n]};
            const double C = -3.0 * (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
            double S = 0.0;
            for (int k = 0; k < lat.q; ++k) {
                const auto& c = lat.c[static_cast<std::size_t>(k)];
                const double B = 3.0 * (c[0] * up[0] + c[1] * up[1] + c[2] * up[2]);
                const double w = lat.w[static_cast<std::size_t>(k)];
                S += std::fabs(w * rho0) * (0.5 * (B * B + std::fabs(C)) + std::fabs(B)) + std::fabs(w * (rho0 - 1.0));
            }
            const double e_f = 16.0 * eps * S;
            const double tol_rho = 2.0 * (e_f + q * eps * (S + std::fabs(rho0 - 1.0)) + eps * rho0);
            const double tol_j = 2.0 * (e_f + q * eps * S);
            double tol_u[3], diff_u[3];
            for (std::size_t a = 0; a < 3; ++a) {
                tol_u[a] = (tol_j + std::fabs(up[a]) * tol_rho) / rho0 + 8.0 * eps * std::fabs(up[a]);
                diff_u[a] = std::fabs(static_cast<double>(u[a * n_cells + n]) - up[a]);
                worst_ratio = std::max(worst_ratio, diff_u[a] / tol_u[a]);
                worst_diff = std::max(worst_diff, diff_u[a]);
            }
            const double diff_rho = std::fabs(static_cast<double>(rho[n]) - rho0);
            worst_ratio = std::max(worst_ratio, diff_rho / tol_rho);
            worst_diff = std::max(worst_diff, diff_rho);
            csv.row({wall == md::WallMode::one_step ? 0.0 : 1.0, static_cast<double>(n), s.rho[n], rho[n], tol_rho, s.u[n], u[n], tol_u[0], s.u[n_cells + n], u[n_cells + n], tol_u[1],
                     s.u[2 * n_cells + n], u[2 * n_cells + n], tol_u[2]});
        }
        MESSAGE("m12c fields at t = 0: largest ratio difference / tolerance " << worst_ratio << ", largest difference " << worst_diff << " over " << cells.size() << " cells");
        CHECK(worst_ratio <= 1.0);
    }
    csv.write(turbolbm_m08::output_dir("m12c_fields_t0") / "fields_t0.csv");
}

TEST_CASE("a consumer at time 0 is served by finalisation") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();

    Rig ref(reg, cfg);
    ref.drv.setup();
    ref.drv.run(1, "writing");
    const std::vector<std::byte> rho_ref = ref.drv.read_field("rho");

    SUBCASE("start 0, every 5: setup(); run(6) calls at 0 and 5 and runs one writing step") {
        Rig r(reg, cfg);
        std::vector<std::uint64_t> times;
        std::vector<long long> valid;
        std::vector<std::byte> rho0;
        sm::Consumer c;
        c.name = "t0";
        c.fields = {"rho", "u"};
        c.start = 0;
        c.every = 5;
        c.on_sample = [&](sm::Driver& d, std::uint64_t t) {
            times.push_back(t);
            valid.push_back(vtime(d, "rho"));
            if (t == 0) rho0 = d.read_field("rho");
        };
        r.drv.add_consumer(c);
        r.drv.setup();
        r.drv.run(6);
        const sm::RunStats st = r.drv.finish();
        CHECK(times == std::vector<std::uint64_t>{0, 5});
        CHECK(valid == std::vector<long long>{0, 5});
        CHECK(st.writing_steps == 1);
        CHECK(st.moments_passes == 0);
        CHECK(st.steps == 6);
        CHECK(differing(rho0, rho_ref) == 0);
    }
    SUBCASE("start 0, every 0: only the call at 0, no writing step") {
        Rig r(reg, cfg);
        std::vector<std::uint64_t> times;
        sm::Consumer c;
        c.name = "once";
        c.fields = {"rho"};
        c.start = 0;
        c.every = 0;
        c.on_sample = [&](sm::Driver&, std::uint64_t t) { times.push_back(t); };
        r.drv.add_consumer(c);
        r.drv.setup();
        r.drv.run(6);
        const sm::RunStats st = r.drv.finish();
        CHECK(times == std::vector<std::uint64_t>{0});
        CHECK(st.writing_steps == 0);
        CHECK(st.moments_passes == 0);
    }
    SUBCASE("run(0) right after setup serves the consumer due at 0 without any pass") {
        Rig r(reg, cfg);
        std::vector<std::uint64_t> times;
        sm::Consumer c;
        c.name = "zero";
        c.fields = {"rho"};
        c.start = 0;
        c.every = 5;
        c.on_sample = [&](sm::Driver&, std::uint64_t t) { times.push_back(t); };
        r.drv.add_consumer(c);
        r.drv.setup();
        r.drv.run(0);
        const sm::RunStats st = r.drv.finish();
        CHECK(times == std::vector<std::uint64_t>{0});
        CHECK(st.writing_steps == 0);
        CHECK(st.moments_passes == 0);
        r.drv.run(0);
        CHECK(times == std::vector<std::uint64_t>{0});
    }
    SUBCASE("a second setup() serves the consumer at 0 again") {
        Rig r(reg, cfg);
        std::vector<std::uint64_t> times;
        sm::Consumer c;
        c.name = "again";
        c.fields = {"rho"};
        c.start = 0;
        c.every = 5;
        c.on_sample = [&](sm::Driver&, std::uint64_t t) { times.push_back(t); };
        r.drv.add_consumer(c);
        r.drv.setup();
        r.drv.run(6);
        r.drv.setup();
        r.drv.run(1);
        CHECK(times == std::vector<std::uint64_t>{0, 5, 0});
        CHECK(r.drv.finish().writing_steps == 1);
    }
}
