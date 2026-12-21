#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "reference/pair_rig.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#include "force/force_mirror.hpp"

using namespace turbolbm_m13b;

namespace {

struct Tol {
    double rho = 0, u[3] = {0, 0, 0};
};

Tol tolerances(const turbolbm::Lattice& lat, md::Elem storage, double rho0, const double up[3], const double F[3]) {
    const double eps = std::ldexp(1.0, -24);
    const int q = lat.q;
    const double usq = up[0] * up[0] + up[1] * up[1] + up[2] * up[2];
    const double C = -3.0 * usq;
    double S = 0.0;
    for (int i = 0; i < q; ++i) {
        const double B = 3.0 * (lat.c[static_cast<std::size_t>(i)][0] * up[0] + lat.c[static_cast<std::size_t>(i)][1] * up[1] + lat.c[static_cast<std::size_t>(i)][2] * up[2]);
        const double w = lat.w[static_cast<std::size_t>(i)];
        S += std::fabs(w * rho0) * (0.5 * (B * B + std::fabs(C)) + std::fabs(B)) + std::fabs(w * (rho0 - 1.0));
    }
    double term16 = 0.0;
    if (storage == md::Elem::f16s) term16 = std::ldexp(S, -11) + q * std::ldexp(1.0, -40);
    if (storage == md::Elem::f16c) term16 = std::ldexp(S, -12) + q * std::ldexp(1.0, -26);
    const double e_f = 16.0 * eps * S + term16;
    Tol t;
    t.rho = 2.0 * (e_f + q * eps * (S + std::fabs(rho0 - 1.0)) + eps * rho0);
    const double tol_j = 2.0 * (e_f + q * eps * S);
    for (int a = 0; a < 3; ++a) t.u[a] = (tol_j + std::fabs(up[a]) * t.rho) / rho0 + 8.0 * eps * (std::fabs(up[a]) + std::fabs(F[a]) / rho0);
    return t;
}

struct Worst {
    double rho = 0, u = 0;
    std::size_t cells = 0, bad = 0;
};

}

TEST_CASE("state at time 0: rho and u of the fluid cells away from walls equal rho0 and u' + F / (2 rho0) within the derived tolerance, every lattice, f32, f16s and f16c") {
    struct Case {
        const LatSpec* lat;
        md::Elem storage;
    };
    std::vector<Case> cases;
    for (const LatSpec& l : lattices())
        for (const md::Elem s : {md::Elem::f32, md::Elem::f16s}) cases.push_back({&l, s});
    for (const char* name : {"d2q9", "d3q19"}) cases.push_back({&lat_spec(name), md::Elem::f16c});

    turbolbm_m09b::Csv17 summary({"lattice_q", "storage_f32_0_f16s_1_f16c_2", "state_brief_0_sparse_1_rest_2", "wall_mode_one_step_0_implicit_1", "program_prod_0_ref_1", "cells", "max_ratio_rho", "max_ratio_u"});
    const std::filesystem::path dir = turbolbm_m08::output_dir("m13_state_t0");
    const std::vector<std::string> head = {"program_prod_0_ref_1", "cell", "rho0", "rho", "tol_rho", "u0_x", "u_x", "tol_u_x", "u0_y", "u_y", "tol_u_y", "u0_z", "u_z", "tol_u_z"};

    for (const Case& c : cases) {
        const turbolbm::Lattice& lat = turbolbm::lattice(c.lat->name);
        std::vector<std::pair<int, md::WallMode>> variants = {{0, md::WallMode::one_step}, {1, md::WallMode::one_step}};
        if (c.storage == md::Elem::f32) variants.insert(variants.end(), {{2, md::WallMode::one_step}, {2, md::WallMode::implicit}});
        for (const auto& [state, mode] : variants) {
            const bool sparse = state == 1, rest = state == 2;
            const Row row{*c.lat, Coll::srt, c.storage, mode};
            const std::string tag = rest ? std::string(mode == md::WallMode::one_step ? " rest one_step" : " rest implicit") : std::string(sparse ? " sparse" : " baseline");
            INFO("lattice " << std::string(c.lat->name) << ", storage " << std::string(storage_name(c.storage)) << tag);
            HostState hs = make_state(*c.lat, sparse ? Fractions{0.015, 0.003, 0.003} : Fractions{});
            if (rest) std::fill(hs.u.begin(), hs.u.end(), 0.0f);
            const std::size_t N = static_cast<std::size_t>(hs.n_cells);
            const std::array<double, 3> Fd = rest ? std::array<double, 3>{0.0, 0.0, 0.0} : body_force(lat);
            const double F[3] = {static_cast<double>(static_cast<float>(Fd[0])), static_cast<double>(static_cast<float>(Fd[1])), static_cast<double>(static_cast<float>(Fd[2]))};

            std::vector<std::size_t> cells;
            for (std::size_t n = 0; n < N; ++n) {
                if (!hs.updated(n)) continue;
                bool clear = true;
                for (int k = 1; k < lat.q && clear; ++k) clear = !hs.wall_link(n, k);
                if (clear || rest) cells.push_back(n);
            }
            if (sparse) REQUIRE(cells.size() >= 50);
            MESSAGE(std::string(c.lat->name) << " " << std::string(storage_name(c.storage)) << tag << ": " << cells.size() << " cells away from walls");
            if (cells.empty()) continue;

            turbolbm_m09b::Csv17 csv(head);
            for (const bool reference : {false, true}) {
                INFO("program " << std::string(reference ? "streaming.two_array" : "streaming.inplace"));
                md::ModelConfig scfg = config_of(row, reference ? "streaming.two_array" : "streaming.inplace");
                if (rest) scfg.params["body_force"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
                Side side(std::move(scfg));
                side.load(hs);
                side.drv->setup();
                side.drv->run(1, "writing");
                const std::vector<float> rho = turbolbm_m09b::floats_of(side.drv->read_field("rho")), u = turbolbm_m09b::floats_of(side.drv->read_field("u"));
                REQUIRE(rho.size() == N);
                REQUIRE(u.size() == static_cast<std::size_t>(lat.dim) * N);

                Worst w;
                for (const std::size_t n : cells) {
                    const double rho0 = static_cast<double>(hs.rho[n]);
                    const double u0v[3] = {static_cast<double>(hs.u[n]), static_cast<double>(hs.u[N + n]), static_cast<double>(hs.u[2 * N + n])};
                    double up[3];
                    for (int a = 0; a < 3; ++a) up[a] = static_cast<double>(turbolbm_m16::prepare_u(hs.u[static_cast<std::size_t>(a) * N + n], static_cast<float>(F[a]), hs.rho[n]));
                    const Tol tol = tolerances(lat, c.storage, rho0, up, F);
                    std::vector<double> row_csv = {reference ? 1.0 : 0.0, static_cast<double>(n), rho0, static_cast<double>(rho[n]), tol.rho};
                    const double d_rho = std::fabs(static_cast<double>(rho[n]) - rho0);
                    const double r_rho = d_rho / tol.rho;
                    w.rho = std::max(w.rho, std::isnan(r_rho) ? 1e300 : r_rho);
                    bool bad = !(r_rho <= 1.0);
                    for (int a = 0; a < 3; ++a) {
                        if (a >= lat.dim) {
                            row_csv.insert(row_csv.end(), {0.0, 0.0, 0.0});
                            continue;
                        }
                        const double u0 = u0v[a];
                        const double ua = static_cast<double>(u[static_cast<std::size_t>(a) * N + n]);
                        const double r_u = std::fabs(ua - u0) / tol.u[a];
                        w.u = std::max(w.u, std::isnan(r_u) ? 1e300 : r_u);
                        bad = bad || !(r_u <= 1.0);
                        row_csv.insert(row_csv.end(), {u0, ua, tol.u[a]});
                    }
                    w.bad += bad ? 1u : 0u;
                    csv.row(row_csv);
                }
                w.cells = cells.size();
                MESSAGE(std::string(c.lat->name) << " " << std::string(storage_name(c.storage)) << tag << std::string(reference ? " two_array" : " inplace") << ": " << w.cells << " cells, largest ratio rho " << w.rho << ", u " << w.u);
                CHECK(w.rho <= 1.0);
                CHECK(w.u <= 1.0);
                CHECK(w.bad == 0);
                summary.row({static_cast<double>(lat.q), c.storage == md::Elem::f32 ? 0.0 : (c.storage == md::Elem::f16s ? 1.0 : 2.0), static_cast<double>(state), mode == md::WallMode::implicit ? 1.0 : 0.0, reference ? 1.0 : 0.0, static_cast<double>(w.cells), w.rho, w.u});
            }
            csv.write(dir / (std::string(c.lat->name) + "_" + storage_name(c.storage) + (rest ? std::string(mode == md::WallMode::one_step ? "_rest_one_step" : "_rest_implicit") : std::string(sparse ? "_sparse" : "")) + ".csv"));
        }
    }
    summary.write(dir / "ratios.csv");
}
