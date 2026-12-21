#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "../sim_core/m12b_rig.hpp"
#include "pressure_rig.hpp"

using namespace turbolbm_m17d;
namespace be = turbolbm::backend;
namespace sm = turbolbm::sim;

namespace {

double feq_shifted(const turbolbm::Lattice& lat, int k, double rho, const double u[3]) {
    double cu = 0.0, uu = 0.0;
    for (int a = 0; a < 3; ++a) {
        cu += static_cast<double>(lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]) * u[a];
        uu += u[a] * u[a];
    }
    const double w = lat.w[static_cast<std::size_t>(k)];
    return w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu) - w;
}

struct Worst {
    double v = 0.0;
    std::string where;
    void note(double d, const std::string& w) {
        if (std::isnan(d)) d = 1e300;
        if (d > v) {
            v = d;
            where = w;
        }
    }
};

}

TEST_CASE("uniform flow is a fixed point: the equilibrium of the flow is reproduced after 1 and 10 steps, the dropped quadratic term and the dropped factor rho_w would be seen") {
    const std::vector<m13::LatSpec> lats = {{"d2q9", {12, 8, 1}}, {"d3q19", {12, 6, 6}}};
    for (const m13::LatSpec& lat : lats) {
        const turbolbm::Lattice& L = turbolbm::lattice(lat.name);
        const m13::Row row = pressure_row(lat, false, false, false);
        INFO("row: " << m13::label(row));
        m13::HostState hs = m17c::blank_state(lat, 1.01f);
        const std::size_t N = static_cast<std::size_t>(hs.n_cells);
        const float uf[3] = {0.05f, 0.02f, 0.03f};
        for (int a = 0; a < L.dim; ++a)
            for (std::size_t n = 0; n < N; ++n) hs.u[static_cast<std::size_t>(a) * N + n] = uf[a];
        for (std::uint32_t z = 0; z < lat.box[2]; ++z)
            for (std::uint32_t y = 0; y < lat.box[1]; ++y) {
                hs.kind[static_cast<std::size_t>(hs.block.owned_index(0, y, z))] = m13::Kind::pressure;
                hs.kind[static_cast<std::size_t>(hs.block.owned_index(lat.box[0] - 1, y, z))] = m13::Kind::pressure;
            }
        const double rho = static_cast<double>(1.01f);
        double u[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < L.dim; ++a) u[a] = static_cast<double>(uf[a]);
        const std::vector<std::uint64_t> list = outlet_list(hs);
        REQUIRE(!list.empty());

        m13::Side side(m17c::without_force(m13::config_of(row, "streaming.inplace")));
        side.load(hs);
        side.drv->setup();
        CHECK(side.drv->warnings().empty());

        std::uint64_t done = 0;
        for (const std::uint64_t target : {1u, 10u}) {
            side.drv->run(target - done, "lean");
            done = target;
            const std::vector<float> in = side.drv->incoming("f"), out = side.drv->outgoing("f");
            const std::vector<float> payload = turbolbm_m09b::floats_of(side.drv->read_field("outlet_u_prev"));
            REQUIRE(in.size() == static_cast<std::size_t>(L.q) * N);
            REQUIRE(out.size() == static_cast<std::size_t>(L.q) * N);
            REQUIRE(payload.size() == 3 * list.size());
            Worst w_in, w_refl, w_out, w_pay, c_quad, c_factor;
            std::size_t links = 0;
            for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
                if (hs.kind[n] != m13::Kind::fluid) continue;
                for (int k = 0; k < L.q; ++k) {
                    const std::size_t at = static_cast<std::size_t>(k) * N + static_cast<std::size_t>(n);
                    const std::string where = "cell " + std::to_string(n) + " k " + std::to_string(k) + " step " + std::to_string(target);
                    const double fk = feq_shifted(L, k, rho, u);
                    w_out.note(std::fabs(static_cast<double>(out[at]) - fk), where);
                    const bool from_pressure = k > 0 && hs.kind[static_cast<std::size_t>(md::neighbour_index(hs.block, L, n, m17c::opp(L, k)))] == m13::Kind::pressure;
                    if (!from_pressure) {
                        w_in.note(std::fabs(static_cast<double>(in[at]) - fk), where);
                        continue;
                    }
                    ++links;
                    const double fo = feq_shifted(L, L.opp[static_cast<std::size_t>(k)], rho, u);
                    w_refl.note(std::fabs(static_cast<double>(in[at]) - fo), where);
                    const double w = L.w[static_cast<std::size_t>(k)];
                    double cu = 0.0, uu = 0.0;
                    for (int a = 0; a < 3; ++a) {
                        cu += static_cast<double>(L.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]) * u[a];
                        uu += u[a] * u[a];
                    }
                    const double base = -fo + 2.0 * w * (rho - 1.0);
                    const double quad = 4.5 * cu * cu - 1.5 * uu;
                    c_quad.note(std::fabs(static_cast<double>(out[at]) - base), where);
                    c_factor.note(std::fabs(static_cast<double>(out[at]) - (base + 2.0 * w * quad)), where);
                }
            }
            for (std::size_t e = 0; e < list.size(); ++e)
                for (int a = 0; a < 3; ++a) {
                    const double want = a < L.dim ? u[a] : 0.0;
                    w_pay.note(std::fabs(static_cast<double>(payload[static_cast<std::size_t>(a) * list.size() + e]) - want), "entry " + std::to_string(e) + " component " + std::to_string(a) + " step " + std::to_string(target));
                }
            MESSAGE(m13::label(row) << " after " << target << " step(s), " << links << " pressure links: largest deviation incoming (other links) " << w_in.v << " [" << w_in.where << "], incoming (pressure links, reflected value) "
                                    << w_refl.v << " [" << w_refl.where << "], outgoing " << w_out.v << " [" << w_out.where << "], payload " << w_pay.v << " [" << w_pay.where << "]; negative controls: without the quadratic term "
                                    << c_quad.v << ", without the factor rho_w " << c_factor.v);
            CHECK(links > 0);
            CHECK(w_in.v <= 1e-6);
            CHECK(w_refl.v <= 1e-6);
            CHECK(w_out.v <= 1e-6);
            CHECK(w_pay.v <= 1e-6);
            CHECK(c_quad.v > 1e-4);
            CHECK(c_factor.v > 3e-6);
        }
    }
}

namespace {

struct MomentsRig {
    sm::BuiltModel built;
    sm::Driver drv;
    MomentsRig(md::ModelConfig cfg, const m13::HostState& hs)
        : built(sm::build_model(be::test_device(), m13::modules(), std::move(cfg))),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(m13::modules(), built)) {
        const md::BitGroup* kind = built.registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        turbolbm_m09b::State st(static_cast<std::size_t>(hs.n_cells));
        for (std::size_t n = 0; n < st.celltype.size(); ++n) st.celltype[n] = kind->code(m13::kind_name(hs.kind[n]));
        st.rho = hs.rho;
        st.u.assign(hs.u.begin(), hs.u.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(hs.L->dim) * st.celltype.size()));
        turbolbm_m09b::load_state(drv, built, st);
    }
};

}

TEST_CASE("payload in a moments-only pass: run(1), a read of rho, run(1) equals run(2)") {
    const m13::LatSpec& lat = m13::lat_spec("d2q9");
    const m13::Row row = pressure_row(lat, true, true, false);
    INFO("row: " << m13::label(row));
    m13::HostState hs = m13::make_state(lat, m13::Fractions{0.15, 0.05, 0.05, 0.0, true});
    pressure_densities(hs);
    REQUIRE(!outlet_list(hs).empty());
    md::ModelConfig cfg = m13::config_of(row, "streaming.inplace");
    cfg.flavours.push_back(md::Flavour::moments_only);

    MomentsRig a(cfg, hs), b(cfg, hs);
    a.drv.setup();
    b.drv.setup();
    a.drv.run(1, "lean");
    const std::vector<float> rho1 = turbolbm_m09b::floats_of(a.drv.read("rho"));
    REQUIRE(rho1.size() == static_cast<std::size_t>(hs.n_cells));
    a.drv.run(1, "lean");
    b.drv.run(2, "lean");
    CHECK(a.drv.step() == 2u);
    CHECK(b.drv.step() == 2u);
    CHECK(m13::differing(a.drv.incoming("f"), b.drv.incoming("f")) == 0);
    CHECK(m13::differing(turbolbm_m09b::floats_of(a.drv.read_field("f")), turbolbm_m09b::floats_of(b.drv.read_field("f"))) == 0);
    CHECK(m13::differing(turbolbm_m09b::floats_of(a.drv.read_field("outlet_u_prev")), turbolbm_m09b::floats_of(b.drv.read_field("outlet_u_prev"))) == 0);
    CHECK(m13::differing(turbolbm_m09b::floats_of(a.drv.read("rho")), turbolbm_m09b::floats_of(b.drv.read("rho"))) == 0);
    CHECK(m13::differing(turbolbm_m09b::floats_of(a.drv.read("u")), turbolbm_m09b::floats_of(b.drv.read("u"))) == 0);
}
