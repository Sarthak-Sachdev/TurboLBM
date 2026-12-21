#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "force/m16_rig.hpp"
#include "base/f16.hpp"
#include "model/gen_storage/f16c_soft.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "force/force_mirror.hpp"

using namespace turbolbm_m16;

namespace {

struct Lat {
    const char* name;
    std::array<std::uint32_t, 3> box;
};

struct Row {
    Lat lat;
    md::Elem storage;
    md::WallMode mode;
};

float through_storage(md::Elem storage, float x) {
    if (storage == md::Elem::f16s) return turbolbm::f16s_decode(turbolbm::f16s_encode(x));
    if (storage == md::Elem::f16c) {
        const std::uint32_t b = bits(x);
        const std::uint32_t d = turbolbm::model::f16c_soft_decode(turbolbm::model::f16c_soft_encode(b));
        float y;
        std::memcpy(&y, &d, 4);
        return y;
    }
    return x;
}

std::vector<float> stored_velocity(const State& s, bool prepare, bool with_field, std::array<double, 3> bf = {1e-5, -2e-5, 1.5e-5}) {
    const turbolbm::Lattice& lat = turbolbm::lattice(s.lattice);
    const float body[3] = {static_cast<float>(bf[0]), static_cast<float>(bf[1]), lat.dim == 3 ? static_cast<float>(bf[2]) : 0.0f};
    std::vector<float> v(3 * s.N, 0.0f);
    for (std::size_t n = 0; n < s.N; ++n) {
        if (!s.updated(n)) continue;
        const std::array<float, 3> fld = s.field_at(n);
        float F[3];
        force_at(body, with_field ? fld.data() : nullptr, F);
        for (int a = 0; a < lat.dim; ++a) {
            const float u0 = s.u[static_cast<std::size_t>(a) * s.N + n];
            v[static_cast<std::size_t>(a) * s.N + n] = (s.kind[n] == K::fluid && prepare) ? prepare_u(u0, F[a], s.rho[n]) : u0;
        }
    }
    return v;
}

std::vector<float> expected_incoming(const State& s, const std::vector<float>& v, md::Elem storage = md::Elem::f32) {
    const turbolbm::Lattice& lat = turbolbm::lattice(s.lattice);
    std::vector<float> in(static_cast<std::size_t>(lat.q) * s.N, 0.0f);
    for (std::size_t n = 0; n < s.N; ++n) {
        if (!s.updated(n)) continue;
        const float u[3] = {v[n], v[s.N + n], lat.dim == 3 ? v[2 * s.N + n] : 0.0f};
        float feq[27];
        feq_sh(lat, s.rho[n], u, feq);
        for (int i = 0; i < lat.q; ++i) feq[i] = through_storage(storage, feq[i]);
        for (int i = 0; i < lat.q; ++i) {
            const std::array<int, 3>& c = lat.c[static_cast<std::size_t>(i)];
            const std::size_t up = s.shifted(n, {-c[0], -c[1], -c[2]});
            in[static_cast<std::size_t>(i) * s.N + n] = s.updated(up) ? feq[i] : feq[lat.opp[static_cast<std::size_t>(i)]];
        }
    }
    return in;
}

std::size_t cells_differing(const State& s, const std::vector<float>& got, const std::vector<float>& want, int q, bool fluid_only) {
    std::size_t d = 0;
    for (std::size_t n = 0; n < s.N; ++n) {
        if (!s.updated(n) || (fluid_only && s.kind[n] != K::fluid)) continue;
        bool differ = false;
        for (int i = 0; i < q; ++i) differ = differ || bits(got[static_cast<std::size_t>(i) * s.N + n]) != bits(want[static_cast<std::size_t>(i) * s.N + n]);
        d += differ ? 1u : 0u;
    }
    return d;
}

}

TEST_CASE("initial store with a force field against the host mirror, one_step and implicit") {
    const Lat d2 = {"d2q9", {24, 20, 1}}, d3 = {"d3q19", {12, 10, 8}};
    std::vector<Row> rows;
    for (const Lat& l : {d2, d3})
        for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) rows.push_back({l, md::Elem::f32, mode});
    rows.push_back({d2, md::Elem::f16s, md::WallMode::one_step});
    rows.push_back({d3, md::Elem::f16c, md::WallMode::implicit});
    turbolbm_m09b::Csv17 csv({"lattice_q", "mode_one_step_0_implicit_1", "cell", "comp", "u0", "u_read", "difference"});
    for (const Row& row : rows) {
        const Lat& l = row.lat;
        const md::Elem storage = row.storage;
        const md::WallMode mode = row.mode;
        const turbolbm::Lattice& lat = turbolbm::lattice(l.name);
        {
            INFO("lattice " << l.name << " storage " << (storage == md::Elem::f32 ? "f32" : (storage == md::Elem::f16s ? "f16s" : "f16c")) << " mode " << (mode == md::WallMode::one_step ? "one_step" : "implicit"));
            const State s = make_state(l.name, l.box);
            const std::size_t N = s.N;
            std::size_t n_fluid = 0, n_eq = 0, n_wall = 0;
            for (std::size_t n = 0; n < N; ++n) {
                n_fluid += s.kind[n] == K::fluid ? 1u : 0u;
                n_eq += s.kind[n] == K::equilibrium ? 1u : 0u;
                n_wall += s.kind[n] == K::wall ? 1u : 0u;
            }
            REQUIRE(n_fluid > 100);
            REQUIRE(n_eq >= 5);
            REQUIRE(n_wall >= 20);

            Spec spec;
            spec.lattice = l.name;
            spec.box = l.box;
            spec.prescribed = true;
            spec.mode = mode;
            spec.storage = storage;
            Rig r(spec);
            load(r, s);
            r.drv.setup();
            CHECK(r.drv.step() == 0);
            for (const std::string& w : r.drv.warnings()) CHECK(w.rfind("[CORE-11]", 0) == 0);
            const std::vector<float> got_in = r.drv.incoming("f");
            REQUIRE(got_in.size() == static_cast<std::size_t>(lat.q) * N);

            const std::vector<float> v = stored_velocity(s, true, true);
            const std::vector<float> want_in = expected_incoming(s, v, storage);
            const std::size_t d_a = cells_differing(s, got_in, want_in, lat.q, false);
            CHECK(d_a == 0);
            std::size_t wall_nonzero = 0;
            for (std::size_t n = 0; n < N; ++n)
                if (!s.updated(n))
                    for (int i = 0; i < lat.q; ++i) wall_nonzero += (bits(got_in[static_cast<std::size_t>(i) * N + n]) << 1) != 0u ? 1u : 0u;
            CHECK(wall_nonzero == 0);

            if (storage == md::Elem::f32) {
                const std::vector<float> unreduced = expected_incoming(s, stored_velocity(s, false, true));
                const std::size_t d = cells_differing(s, got_in, unreduced, lat.q, true);
                MESSAGE(l.name << " negative control (a): the mirror without the preparation differs at " << d << " of " << n_fluid << " fluid cells");
                CHECK(d == n_fluid);
            }

            {
                const std::vector<float> rho = floats(r.drv.read_field("rho")), u = floats(r.drv.read_field("u"));
                REQUIRE(rho.size() == N);
                REQUIRE(u.size() == static_cast<std::size_t>(lat.dim) * N);
                std::size_t changed = 0;
                for (std::size_t n = 0; n < N; ++n) {
                    if (s.kind[n] == K::fluid) continue;
                    changed += bits(rho[n]) != bits(s.rho[n]) ? 1u : 0u;
                    for (int a = 0; a < lat.dim; ++a) changed += bits(u[static_cast<std::size_t>(a) * N + n]) != bits(s.u[static_cast<std::size_t>(a) * N + n]) ? 1u : 0u;
                }
                CHECK(changed == 0);
            }

            if (storage == md::Elem::f32) {
                const std::vector<float> rho = floats(r.drv.read("rho")), u = floats(r.drv.read("u"));
                REQUIRE(rho.size() == N);
                REQUIRE(u.size() == static_cast<std::size_t>(lat.dim) * N);
                std::size_t looked = 0, bad = 0;
                double worst_u = 0.0, worst_rho = 0.0;
                for (std::size_t n = 0; n < N; ++n) {
                    if (s.kind[n] != K::fluid) continue;
                    bool clear = true;
                    for (int k = 1; k < lat.q && clear; ++k) clear = s.kind[s.shifted(n, lat.c[static_cast<std::size_t>(k)])] != K::wall;
                    if (!clear) continue;
                    ++looked;
                    const double dr = std::fabs(static_cast<double>(rho[n]) - static_cast<double>(s.rho[n]));
                    worst_rho = std::max(worst_rho, dr);
                    bool cell_bad = !(dr <= 1e-7);
                    for (int a = 0; a < lat.dim; ++a) {
                        const std::size_t at = static_cast<std::size_t>(a) * N + n;
                        const double diff = static_cast<double>(u[at]) - static_cast<double>(s.u[at]);
                        worst_u = std::max(worst_u, std::fabs(diff));
                        cell_bad = cell_bad || !(std::fabs(diff) <= 1e-8);
                        csv.row({static_cast<double>(lat.q), mode == md::WallMode::implicit ? 1.0 : 0.0, static_cast<double>(n), static_cast<double>(a), static_cast<double>(s.u[at]), static_cast<double>(u[at]), diff});
                    }
                    bad += cell_bad ? 1u : 0u;
                }
                MESSAGE(l.name << " (c): " << looked << " cells away from walls, largest |u - u0| " << worst_u << ", largest |rho - rho0| " << worst_rho);
                REQUIRE(looked >= 10);
                CHECK(bad == 0);
            }

            {
                r.drv.run(1, "writing");
                const std::vector<float> rho = floats(r.drv.read_field("rho")), u = floats(r.drv.read_field("u"));
                REQUIRE(rho.size() == N);
                REQUIRE(u.size() == static_cast<std::size_t>(lat.dim) * N);
                const float body[3] = {static_cast<float>(1e-5), static_cast<float>(-2e-5), lat.dim == 3 ? static_cast<float>(1.5e-5) : 0.0f};
                std::size_t d_full = 0, d_body_only = 0;
                for (std::size_t n = 0; n < N; ++n) {
                    if (s.kind[n] != K::fluid) continue;
                    float pop[27];
                    for (int k = 0; k < lat.q; ++k) pop[k] = got_in[static_cast<std::size_t>(k) * N + n];
                    float rho_m = 0.0f, j[3];
                    moments_of(lat, pop, rho_m, j);
                    const std::array<float, 3> fld = s.field_at(n);
                    for (const bool with_field : {true, false}) {
                        float F[3], um[3];
                        force_at(body, with_field ? fld.data() : nullptr, F);
                        velocity_of(lat, rho_m, j, F, um);
                        bool differ = bits(rho[n]) != bits(rho_m);
                        for (int a = 0; a < lat.dim; ++a) differ = differ || bits(u[static_cast<std::size_t>(a) * N + n]) != bits(um[a]);
                        (with_field ? d_full : d_body_only) += differ ? 1u : 0u;
                    }
                }
                CHECK(d_full == 0);
                MESSAGE(l.name << " negative control (d): the mirror with the uniform force only differs at " << d_body_only << " of " << n_fluid << " fluid cells");
                CHECK(d_body_only == n_fluid);
            }
        }
    }
    csv.write(turbolbm_m08::output_dir("m16_state_t0") / "state_t0.csv");
}

TEST_CASE("set_parameter of the uniform force before setup() reaches the preparation: incoming(0) equals the mirror with the new value and differs from the mirror with the default") {
    const Lat l = {"d2q9", {24, 20, 1}};
    const State s = make_state(l.name, l.box);
    const std::array<double, 3> neu = {3e-5, 1e-5, 0.0};
    Spec spec;
    spec.lattice = l.name;
    spec.box = l.box;
    spec.prescribed = true;
    Rig r(spec);
    load(r, s);
    r.drv.set_parameter("body_force", std::vector<double>{neu[0], neu[1], neu[2]});
    r.drv.setup();
    const std::vector<float> got = r.drv.incoming("f");
    const turbolbm::Lattice& lat = turbolbm::lattice(l.name);
    REQUIRE(got.size() == static_cast<std::size_t>(lat.q) * s.N);
    std::size_t n_fluid = 0;
    for (std::size_t n = 0; n < s.N; ++n) n_fluid += s.kind[n] == K::fluid ? 1u : 0u;
    const std::size_t d_new = cells_differing(s, got, expected_incoming(s, stored_velocity(s, true, true, neu)), lat.q, false);
    const std::size_t d_default = cells_differing(s, got, expected_incoming(s, stored_velocity(s, true, true)), lat.q, true);
    MESSAGE("the mirror with the default force differs at " << d_default << " of " << n_fluid << " fluid cells");
    CHECK(d_new == 0);
    CHECK(d_default > 0);
}
