#pragma once

#include <cmath>
#include <exception>

#include "matrix/row_rig.hpp"
#include "observe/force_rig.hpp"

namespace turbolbm_l2 {

namespace m19 = turbolbm_m19b;

inline void load_force_row(m13::Side& s, const MatrixRow& r, const m13::HostState& hs) {
    const md::BitGroup* kind = s.built->registry.celltypes.find("kind");
    const md::BitGroup* user = s.built->registry.celltypes.find("user");
    REQUIRE(kind != nullptr);
    REQUIRE(user != nullptr);
    turbolbm_m09b::State st(static_cast<std::size_t>(hs.n_cells));
    for (std::size_t n = 0; n < st.celltype.size(); ++n) {
        st.celltype[n] = kind->code(m13::kind_name(hs.kind[n]));
        if (hs.kind[n] == m13::Kind::wall || hs.kind[n] == m13::Kind::moving_wall) st.celltype[n] |= user->code("u1");
    }
    st.rho = hs.rho;
    st.u.assign(hs.u.begin(), hs.u.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(hs.L->dim) * st.celltype.size()));
    turbolbm_m09b::load_state(*s.drv, *s.built, st);
    if (r.force == Frc::field) s.drv->write_field("force_static", turbolbm_m09b::bytes_of(static_force_field(hs)));
}

inline std::size_t force_differs(const sm::ForceResult& a, const sm::ForceResult& b, std::string* first) {
    std::size_t d = 0;
    const auto note = [&](const std::string& what) {
        if (d++ == 0 && first != nullptr) *first = what;
    };
    for (std::size_t c = 0; c < 12; ++c)
        if (!(a.raw[c] == b.raw[c])) {
            const int s = (c >= 3 && c <= 5) || c >= 9 ? a.s_torque : a.s_force;
            note("raw[" + std::to_string(c) + "] " + std::to_string(a.raw[c].to_double(s)) + " against " + std::to_string(b.raw[c].to_double(s)));
        }
    if (a.links != b.links) note("links " + std::to_string(a.links) + " against " + std::to_string(b.links));
    if (a.step != b.step) note("step " + std::to_string(a.step) + " against " + std::to_string(b.step));
    if (a.s_torque != b.s_torque) note("s_torque " + std::to_string(a.s_torque) + " against " + std::to_string(b.s_torque));
    if (a.R != b.R) note("R");
    if (std::memcmp(a.force.data(), b.force.data(), sizeof a.force) != 0 || std::memcmp(a.torque.data(), b.torque.data(), sizeof a.torque) != 0 ||
        std::memcmp(a.force_rel.data(), b.force_rel.data(), sizeof a.force_rel) != 0 || std::memcmp(a.torque_rel.data(), b.torque_rel.data(), sizeof a.torque_rel) != 0)
        note("derived force or torque values");
    return d;
}

inline m19::MirrorInput force_input(m13::Side& s, const MatrixRow& r, const m19::Geometry& g) {
    m19::MirrorInput in;
    in.hs = &g.hs;
    in.body = &g.body;
    in.user = &g.user;
    in.outgoing = s.drv->outgoing("f");
    in.incoming = s.drv->incoming("f");
    in.rho = floats_of_field(*s.drv, "rho");
    in.u = floats_of_field(*s.drv, "u");
    if (has_pressure(r)) {
        in.outlet = floats_of_field(*s.drv, "outlet_u_prev");
        in.outlet_list = turbolbm_m17d::outlet_list(g.hs);
    }
    return in;
}

inline void force_check_body(const MatrixRow& row, const m13::HostState& row_hs, m13::Side& p, m13::Side& q, Tally& tl) {
    m13::HostState hs = row_hs;
    if (!has_moving(row)) {
        const std::size_t Nc = static_cast<std::size_t>(hs.n_cells);
        const float uw[3] = {0.03f, -0.02f, 0.01f};
        for (std::size_t n = 0; n < Nc; ++n)
            if (hs.kind[n] == m13::Kind::moving_wall)
                for (int a = 0; a < hs.L->dim; ++a) hs.u[static_cast<std::size_t>(a) * Nc + n] = uw[a];
    }
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    m19::Geometry g;
    g.hs = hs;
    g.body.assign(N, 0u);
    g.user.assign(N, 0u);
    for (std::size_t n = 0; n < N; ++n)
        if (hs.kind[n] == m13::Kind::wall || hs.kind[n] == m13::Kind::moving_wall) g.user[n] = 1u;
    g.has_pressure = has_pressure(row);

    const std::array<std::uint32_t, 3> box = lat_of(row.lat).box;
    sm::ForceBody body;
    body.user = 1;
    body.R = std::array<double, 3>{
        box[0] / 2.0, box[1] / 2.0, hs.L->dim == 3 ? box[2] / 2.0 : 0.0};
    m19::MirrorOptions opt;
    opt.moving_module = has_moving(row);
    opt.local = is_local(row);
    opt.pressure = has_pressure(row);

    std::size_t cm = N;
    int ci = 0;
    for (std::size_t n = 0; n < N && cm == N; ++n) {
        if (hs.kind[n] != m13::Kind::fluid) continue;
        for (int i = 1; i < hs.L->q; ++i) {
            const m13::Kind k = hs.kind[md::neighbour_index(hs.block, *hs.L, n, i)];
            if (k == m13::Kind::wall || k == m13::Kind::moving_wall) {
                cm = n;
                ci = i;
                break;
            }
        }
    }
    REQUIRE(cm < N);

    const std::vector<sm::ForceBody> bodies = {body};
    bool pair = false;
    for (std::size_t n = 0; n < N && !pair; ++n) {
        if (g.user[n] != 1u) continue;
        for (int i = 1; i < hs.L->q; ++i) {
            const std::size_t j = static_cast<std::size_t>(md::neighbour_index(hs.block, *hs.L, n, i));
            if (j != n && hs.kind[j] == m13::Kind::equilibrium) {
                pair = true;
                break;
            }
        }
    }
    const auto warnings_of = [](m13::Side& s) {
        std::size_t c = 0;
        for (const std::string& w : s.drv->warnings()) c += w.find("[CORE-23] user group u1") != std::string::npos ? 1u : 0u;
        return c;
    };
    const std::string ctx = label(row);
    {
        INFO(ctx << ", force control (i) perturbed rho of cell " << cm);
        load_force_row(q, row, hs);
        q.drv->setup();
        const sm::ForceResult qa = q.drv->forces("f", bodies).at(0);
        m13::HostState bad = hs;
        bad.rho[cm] *= 1.01f;
        load_force_row(p, row, bad);
        p.drv->setup();
        const sm::ForceResult pa = p.drv->forces("f", bodies).at(0);
        const std::size_t d = force_differs(pa, qa, nullptr);
        tl.notes += "F control rho " + std::to_string(d) + " components;";
        tl.expect(d > 0);
    }

    load_force_row(p, row, hs);
    load_force_row(q, row, hs);
    p.drv->setup();
    q.drv->setup();
    {
        INFO(ctx << ", CORE-23 warning, geometry has an equilibrium neighbour: " << pair);
        tl.expect(warnings_of(p) == (pair ? 1u : 0u));
        tl.expect(warnings_of(q) == (pair ? 1u : 0u));
        if (pair) tl.notes += "F core23 warning;";
    }
    std::uint64_t t = 0;
    for (const std::uint64_t target : {0u, 1u, 2u, 3u, 100u}) {
        if (target > t) {
            p.drv->run(target - t, "lean");
            q.drv->run(target - t, "lean");
        }
        t = target;
        INFO(ctx << ", check R11 force pass, t " << t);
        const std::vector<sm::ForceResult> a = p.drv->forces("f", bodies);
        const std::vector<sm::ForceResult> b = q.drv->forces("f", bodies);
        REQUIRE(a.size() == 1);
        REQUIRE(b.size() == 1);
        std::string first;
        const std::size_t d = force_differs(a[0], b[0], &first);
        INFO("first difference: " << first);
        tl.expect_zero(d);
        tl.expect(a[0].links > 0);
        const m19::MirrorInput in = force_input(p, row, g);
        const m19::Check ca = m19::check_body(a[0], in, g, body, opt, t);
        const m19::Check cb = m19::check_body(b[0], in, g, body, opt, t);
        tl.expect(ca.equal);
        tl.expect(cb.equal);
        if (t == 0 || t == 100) tl.notes += "F links t" + std::to_string(t) + " " + std::to_string(a[0].links) + ";";
        if (t == 0) {
            {
                m19::MirrorInput nudged = in;
                float& v = nudged.outgoing[static_cast<std::size_t>(ci) * N + cm];
                v = std::nextafter(v, std::numeric_limits<float>::infinity());
                tl.expect(!m19::check_body(a[0], nudged, g, body, opt, t).equal);
            }
            if (!opt.moving_module) {
                m19::MirrorOptions with = opt;
                with.moving_module = true;
                tl.expect(!m19::check_body(a[0], in, g, body, with, t).equal);
            }
            if (opt.moving_module) {
                m19::MirrorOptions without = opt;
                without.moving_module = false;
                tl.expect(!m19::check_body(a[0], in, g, body, without, t).equal);
            }
        }
    }
}

inline void force_check(const MatrixRow& row, const m13::HostState& hs, m13::Side& p, m13::Side& q, Tally& tl) {
    tl.ran("R11");
    try {
        force_check_body(row, hs, p, q, tl);
    } catch (const std::exception& e) {
        INFO(label(row) << ", check R11 force pass threw: " << e.what());
        tl.notes += std::string("F threw ") + e.what() + ";";
        std::printf("[m112d] %s: force check threw: %s\n", label(row).c_str(), e.what());
        tl.expect(false);
    }
}

}
