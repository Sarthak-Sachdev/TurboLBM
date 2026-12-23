#pragma once

#include <algorithm>

#include "bodies_front_rig.hpp"

namespace m311b {

inline void move_single_id(sm::Driver& d, const Conversion& cv, std::uint32_t id) {
    const std::vector<std::uint64_t> need = density_cells(cv);
    const std::vector<float> rho = need.empty() ? std::vector<float>{} : d.body_densities("f", need);
    d.move_body(id, cv.cells, cv.words, mean_densities(cv, need, rho));
}

struct MultiOut {
    std::vector<Snap> snaps;
    std::vector<sm::ForceResult> rows;
    sm::ForceResult last;
    std::array<double, 3> R0{};
    std::size_t moves = 0;
    std::vector<std::array<double, 3>> Rk, Rw;
};

inline MultiOut run_hand_multi(const std::vector<Scenario>& scs, const std::vector<std::uint64_t>& at, std::uint64_t force_every = 0, bool follow_R = false) {
    REQUIRE(!scs.empty());
    const Scenario& sc0 = scs.front();
    const std::uint64_t total = at.back();
    std::vector<HandFront> fronts;
    for (const Scenario& sc : scs) fronts.emplace_back(sc);
    const m24::Case c = fronts[0].grid();
    std::vector<std::uint8_t> all(c.cells(), 0);
    for (const HandFront& f : fronts)
        for (std::size_t n = 0; n < all.size(); ++n) all[n] = static_cast<std::uint8_t>(all[n] | f.mask()[n]);
    ModuleFlags mf;
    mf.lattice = "d2q9";
    mf.moving = true;
    mf.force_body = force_every > 0;
    std::vector<std::string> mods = module_list(mf);
    mods.insert(std::find(mods.begin(), mods.end(), "boundary.moving_wall") + 1, "body.moving");
    if (force_every > 0) mods.insert(std::find(mods.begin(), mods.end(), "observe.force") + 1, "observe.body_ids");
    md::ModelConfig cfg;
    cfg.modules = mods;
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{sc0.shape, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{omega_of(0.1)}, false};
    HandBody h(sm::build_model(be::test_device(), modules(), cfg));
    sm::Schedule sched = sm::make_schedule(sm::program_graph(modules(), h.built.config), sm::ScheduleOptions{});
    sm::bind_kernels(sched, h.built.source);
    sm::DriverOptions opt;
    opt.periodic = std::array<bool, 3>{true, true, true};
    h.drv = std::make_unique<sm::Driver>(be::test_device(), h.built, std::move(sched), opt);
    const Codes codes = codes_of(h.built.registry);
    h.drv->write_field("celltype", celltype_bytes(codes, all));
    h.drv->write_field("rho", bytes(std::vector<float>(c.cells(), 1.0f)));
    h.drv->write_field("u", bytes(std::vector<float>(2 * c.cells(), 0.0f)));
    std::vector<std::pair<std::uint64_t, std::uint32_t>> edge, every_cell;
    for (std::size_t k = 0; k < fronts.size(); ++k) {
        for (const std::uint64_t n : body_cell_list(c, fronts[k].mask())) edge.emplace_back(n, static_cast<std::uint32_t>(k + 1));
        for (std::size_t n = 0; n < all.size(); ++n)
            if (fronts[k].mask()[n] != 0) every_cell.emplace_back(n, static_cast<std::uint32_t>(k + 1));
    }
    const auto install = [&](const char* field, std::vector<std::pair<std::uint64_t, std::uint32_t>>& v) {
        std::sort(v.begin(), v.end());
        std::vector<std::uint64_t> cells;
        std::vector<std::uint32_t> ids;
        for (const auto& e : v) {
            cells.push_back(e.first);
            ids.push_back(e.second);
        }
        h.drv->set_sparse_list(field, cells, u32_bytes(ids));
    };
    install("body_cells", edge);
    if (force_every > 0) install("body_id", every_cell);
    std::vector<std::array<sm::ParamTable, 3>> tabs(scs.size());
    for (std::size_t k = 0; k < scs.size(); ++k) {
        sm::ParamTable& U = tabs[k][0];
        sm::ParamTable& Om = tabs[k][1];
        sm::ParamTable& R = tabs[k][2];
        wall_tables(scs[k], total + 1, U, Om, R);
        const std::string b = "body" + std::to_string(k + 1);
        h.drv->set_parameter(b + "_U", U);
        h.drv->set_parameter(b + "_Omega", Om);
        h.drv->set_parameter(b + "_R", R);
    }
    h.drv->setup();
    MultiOut out;
    sm::ForceBody fb;
    fb.id = 1;
    if (force_every > 0) {
        std::array<double, 3> sum{};
        std::size_t cnt = 0;
        for (std::size_t n = 0; n < all.size(); ++n) {
            if (fronts[0].mask()[n] == 0) continue;
            const std::array<std::int64_t, 3> p = coords_of(c, n);
            for (std::size_t a = 0; a < 3; ++a) sum[a] += static_cast<double>(p[a]);
            ++cnt;
        }
        for (std::size_t a = 0; a < 3; ++a) out.R0[a] = sum[a] / static_cast<double>(cnt);
        fb.R = out.R0;
    }
    const auto core25_force = [&](std::uint64_t t) {
        std::vector<float> u = floats(h.drv->read_field("u"));
        const std::size_t N = c.cells();
        for (std::size_t k = 0; k < fronts.size(); ++k) {
            const F3 Uf = f32_of(tabs[k][0].values[t]), Of = f32_of(tabs[k][1].values[t]), Rf = f32_of(tabs[k][2].values[t]);
            for (std::size_t n = 0; n < N; ++n) {
                if (fronts[k].mask()[n] == 0) continue;
                const std::array<std::int64_t, 3> p = coords_of(c, n);
                const std::array<float, 3> uw = wall_velocity(true, Uf, Of, Rf, p[0], p[1], p[2]);
                u[n] = uw[0];
                u[N + n] = uw[1];
            }
        }
        h.drv->write_field("u", bytes(u));
        sm::ForceBody fk = fb;
        if (follow_R) {
            const Scenario& s0 = scs[0];
            const std::array<double, 3> X = s0.motion.X(static_cast<double>(t > 0 ? t - 1 : 0));
            const std::array<double, 3> rw{wrap_into(s0.motion.point[0] + X[0], s0.shape[0]), wrap_into(s0.motion.point[1] + X[1], s0.shape[1]), s0.motion.point[2] + X[2]};
            fk.R = std::array<double, 3>{std::round(rw[0]), std::round(rw[1]), rw[2]};
            out.Rk.push_back(*fk.R);
            out.Rw.push_back(rw);
        }
        const sm::ForceBody one[1] = {fk};
        return h.drv->forces("f", one).front();
    };
    std::size_t next = 0;
    for (std::uint64_t t = 0; t < total;) {
        h.drv->run(1);
        ++t;
        for (std::size_t k = 0; k < fronts.size(); ++k) {
            Conversion cv;
            if (fronts[k].update(t, cv, codes)) {
                move_single_id(*h.drv, cv, static_cast<std::uint32_t>(k + 1));
                ++out.moves;
            }
        }
        if (force_every > 0 && t % force_every == 0) out.rows.push_back(core25_force(t));
        if (next < at.size() && t == at[next]) {
            Snap s;
            s.step = t;
            s.body = nonzero_mask(h.drv->read_field("celltype"), c.cells());
            s.rho = h.drv->read("rho");
            s.u = h.drv->read("u");
            out.snaps.push_back(std::move(s));
            ++next;
        }
    }
    if (force_every > 0) out.last = core25_force(total);
    if (follow_R) {
        out.Rk.pop_back();
        out.Rw.pop_back();
    }
    return out;
}

inline std::array<double, 3> shifted_torque(const Scenario& sc, const std::array<double, 3>& R0, const sm::ForceResult& r) {
    const std::array<double, 3> X = sc.motion.X(static_cast<double>(r.step > 0 ? r.step - 1 : 0));
    const std::array<double, 3> d{R0[0] - (sc.motion.point[0] + X[0]), R0[1] - (sc.motion.point[1] + X[1]), R0[2] - (sc.motion.point[2] + X[2])};
    const std::array<double, 3>& F = r.force;
    return {r.torque[0] + (d[1] * F[2] - d[2] * F[1]), r.torque[1] + (d[2] * F[0] - d[0] * F[2]), r.torque[2] + (d[0] * F[1] - d[1] * F[0])};
}

inline Scenario disc_at_scenario(const std::string& name, double cx, double cy, double dx, double dy) {
    Scenario s;
    s.name = name;
    s.spec = sphere({cx, cy, 0.0}, 3.3);
    s.declared = [cx, cy](double x, double y) { return (x - cx) * (x - cx) + (y - cy) * (y - cy) <= 3.3 * 3.3; };
    s.motion.times = {0.0, 60.0};
    s.motion.position = {{0.0, 0.0, 0.0}, {dx, dy, 0.0}};
    s.motion.point = {cx, cy, 0.0};
    return s;
}
inline Scenario bar_at_scenario(const std::string& name, double cx, double dx, double dy, double turn) {
    Scenario s;
    s.name = name;
    s.spec = box({cx - 5.3, 14.7, -1.0}, {cx + 5.3, 17.3, 1.0});
    s.declared = [cx](double x, double y) { return std::fabs(x - cx) <= 5.3 && std::fabs(y - 16.0) <= 1.3; };
    s.motion.times = {0.0, 60.0};
    s.motion.position = {{0.0, 0.0, 0.0}, {dx, dy, 0.0}};
    s.motion.angle = {0.0, turn};
    s.motion.point = {cx, 16.0, 0.0};
    return s;
}

inline ol::Simulation make_multi_sim(const std::vector<Scenario>& scs, const Part& blocks = {1, 1, 1}, bool force_first = false) {
    ol::Simulation sim(opts_b(scs.front().shape, blocks, "D2Q9", 0.1));
    for (std::size_t k = 0; k < scs.size(); ++k) sim.geometry_add_moving(scs[k].spec, scs[k].motion.to_api(), force_first && k == 0);
    return sim;
}
inline std::vector<Snap> run_api_multi(const std::vector<Scenario>& scs, const Part& blocks, const std::vector<std::uint64_t>& at) {
    ol::Simulation sim = make_multi_sim(scs, blocks);
    const std::size_t cells = cells_of(scs.front().shape);
    std::vector<Snap> out;
    std::uint64_t t = 0;
    for (const std::uint64_t a : at) {
        sim.run(a - t);
        t = a;
        out.push_back(api_snap(sim, cells));
    }
    return out;
}
inline std::vector<std::uint64_t> read_times_multi(const std::vector<Scenario>& scs, std::uint64_t every, std::uint64_t total) {
    std::vector<std::uint64_t> out;
    for (std::uint64_t t = every; t <= total; t += every) {
        std::uint64_t r = t;
        for (bool again = true; again;) {
            again = false;
            for (const Scenario& sc : scs)
                for (const std::uint64_t s : revox_steps(sc, total + 3))
                    if (s == r) again = true;
            if (again) ++r;
        }
        out.push_back(r);
    }
    return out;
}

}
