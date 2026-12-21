#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <map>
#include <vector>

#include "blocks_reduce/m25_rig.hpp"

using namespace turbolbm_m25;

namespace {

namespace m13 = turbolbm_m13b;
using Cuts = std::array<std::vector<std::uint32_t>, 3>;

struct FCase {
    const char* lat;
    m24::U3 box;
    Cuts cuts;
    bool local;
    std::uint32_t seed;
    unsigned steps;
};

md::ModelConfig force_cfg(const FCase& fc) {
    m13::Row row{m13::LatSpec{fc.lat, fc.box}, m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
    row.moving = true;
    row.local = fc.local;
    row.pressure = true;
    md::ModelConfig cfg = f19::force_config(row, "streaming.inplace");
    cfg.params["omega"] = md::ParamValue{{1.0 / 0.7}, false};
    cfg.params["body_force"] = md::ParamValue{{1e-5, -4e-6, 0.0}, false};
    return cfg;
}

dm::PartitionSpec partition_of(const FCase& fc) {
    dm::PartitionSpec p;
    p.global = fc.box;
    p.cuts = fc.cuts;
    p.periodic = {true, true, true};
    p.halo = 1;
    p.devices = 1;
    return p;
}

f19::Geometry make_geometry(const FCase& fc) {
    f19::Geometry g = f19::x2_geometry(m13::LatSpec{fc.lat, fc.box}, fc.seed);
    for (std::size_t n = 0; n < g.cells(); ++n) g.user[n] = g.body[n];
    return g;
}

std::vector<std::uint32_t> codes_of(const md::ModelRegistry& reg, const f19::Geometry& g) {
    const md::BitGroup* kind = reg.celltypes.find("kind");
    const md::BitGroup* user = reg.celltypes.find("user");
    REQUIRE(kind != nullptr);
    REQUIRE(user != nullptr);
    std::vector<std::uint32_t> c(g.cells());
    for (std::size_t n = 0; n < c.size(); ++n) {
        c[n] = kind->code(m13::kind_name(g.hs.kind[n]));
        if (g.user[n] != 0u) c[n] |= user->code("u" + std::to_string(g.user[n]));
    }
    return c;
}

sm::ForceBody by_id(std::uint32_t id) {
    sm::ForceBody b;
    b.id = id;
    return b;
}
sm::ForceBody by_user(std::uint32_t u, const std::array<float, 3>& R) {
    sm::ForceBody b;
    b.user = u;
    b.R = std::array<double, 3>{R[0], R[1], R[2]};
    return b;
}

struct Links {
    std::vector<std::map<std::uint32_t, std::uint64_t>> per_block;
    std::uint64_t cut = 0;
    std::map<std::uint32_t, std::uint64_t> total;
};
Links enumerate_links(const f19::Geometry& g, const dm::Partition& part, const char* lattice, const m24::U3& box) {
    const turbolbm::Lattice& lat = turbolbm::lattice(lattice);
    Links out;
    out.per_block.resize(part.blocks().size());
    for (std::size_t n = 0; n < g.cells(); ++n) {
        if (g.hs.kind[n] != m13::Kind::fluid) continue;
        const std::array<std::uint32_t, 3> xyz = g.coord(n);
        const std::uint32_t owner = part.owner(xyz);
        for (int k = 1; k < lat.q; ++k) {
            std::array<std::uint32_t, 3> nb{};
            for (std::size_t a = 0; a < 3; ++a) nb[a] = static_cast<std::uint32_t>((static_cast<int>(xyz[a]) + lat.c[static_cast<std::size_t>(k)][a] + static_cast<int>(box[a])) % static_cast<int>(box[a]));
            const std::size_t m = nb[0] + static_cast<std::size_t>(box[0]) * (nb[1] + static_cast<std::size_t>(box[1]) * nb[2]);
            const m13::Kind kd = g.hs.kind[m];
            if ((kd != m13::Kind::wall && kd != m13::Kind::moving_wall) || g.body[m] == 0u) continue;
            ++out.per_block[owner][g.body[m]];
            ++out.total[g.body[m]];
            if (part.owner(nb) != owner) ++out.cut;
        }
    }
    return out;
}

struct Tally {
    unsigned steps = 0, equal_steps = 0, force_equal_steps = 0, torque_differs_steps = 0;
};

Tally run_force(const FCase& fc, sm::GeometryFault fault, bool control) {
    INFO(fc.lat << (fc.local ? " local" : " reference") << " cuts " << fc.cuts[0].size() << "/" << fc.cuts[1].size() << "/" << fc.cuts[2].size());
    const md::ModelConfig cfg = force_cfg(fc);
    Rig r(cfg, partition_of(fc), fault);
    const f19::Geometry g = make_geometry(fc);
    REQUIRE(g.has_pressure);
    REQUIRE(g.count(m13::Kind::wall) > 0);
    REQUIRE(g.count(m13::Kind::moving_wall) > 0);

    const int dim = turbolbm::lattice(fc.lat).dim;
    r.write("celltype", words_from_codes(r.single->built.registry, codes_of(r.single->built.registry, g)));
    r.write("rho", turbolbm_m09b::bytes_of(g.hs.rho));
    r.write("u", turbolbm_m09b::bytes_of(std::vector<float>(g.hs.u.begin(), g.hs.u.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(dim) * g.cells()))));
    const std::vector<std::uint64_t> cells = g.body_cells();
    std::vector<std::uint32_t> ids;
    for (const std::uint64_t n : cells) ids.push_back(g.body[static_cast<std::size_t>(n)]);
    std::vector<std::byte> payload(ids.size() * sizeof(std::uint32_t));
    std::memcpy(payload.data(), ids.data(), payload.size());
    r.single->drv.set_sparse_list("body_id", cells, payload);
    r.group->set_sparse_list("body_id", cells, payload);
    r.setup();

    const Links links = enumerate_links(g, r.group->partition(), fc.lat, fc.box);
    CHECK(links.total.at(1) > 0);
    CHECK(links.total.at(2) > 0);
    CHECK(links.cut > 0);

    const std::vector<sm::ForceBody> ids12 = {by_id(1), by_id(2)};
    std::vector<sm::ForceBody> users12;
    Tally tally;
    for (unsigned T = 0; T <= fc.steps; ++T) {
        INFO("T = " << T);
        if (T > 0) r.advance(1);
        const std::vector<sm::ForceResult> a = r.single->drv.forces("f", ids12);
        const std::vector<sm::ForceResult> b = r.group->forces("f", ids12);
        REQUIRE(a.size() == 2);
        REQUIRE(b.size() == 2);
        if (T == 0) {
            users12 = {by_user(1, a[0].R), by_user(2, a[1].R)};
            for (std::size_t j = 0; j < 2; ++j) CHECK(a[j].links == links.total.at(static_cast<std::uint32_t>(j + 1)));
        }
        const std::vector<sm::ForceResult> au = r.single->drv.forces("f", users12);
        const std::vector<sm::ForceResult> bu = r.group->forces("f", users12);
        REQUIRE(au.size() == 2);
        REQUIRE(bu.size() == 2);
        bool all_equal = true, force_equal = true, torque_differs = false;
        for (std::size_t j = 0; j < 2; ++j) {
            INFO("body " << j + 1);
            force_equal = force_equal && same_force_raw(a[j], b[j]) && a[j].links == b[j].links && same_force_raw(au[j], bu[j]) && au[j].links == bu[j].links;
            torque_differs = torque_differs || !same_torque_raw(a[j], b[j]) || !same_torque_raw(au[j], bu[j]);
            all_equal = all_equal && same_force(a[j], b[j]) && same_force(au[j], bu[j]);
            if (!control) {
                CHECK(same_force(a[j], b[j]));
                CHECK(same_force(au[j], bu[j]));
                CHECK(same_force(a[j], au[j]));
            }
        }
        if (control) CHECK(force_equal);
        tally.steps += 1;
        tally.equal_steps += all_equal ? 1u : 0u;
        tally.force_equal_steps += force_equal ? 1u : 0u;
        tally.torque_differs_steps += torque_differs ? 1u : 0u;

        if (!control && (T == 0 || T == fc.steps || T == fc.steps / 2)) {
            std::vector<sm::ForceBody> fixed_r;
            for (std::size_t j = 0; j < 2; ++j) {
                sm::ForceBody fb = by_id(static_cast<std::uint32_t>(j + 1));
                fb.R = std::array<double, 3>{a[j].R[0], a[j].R[1], a[j].R[2]};
                fixed_r.push_back(fb);
            }
            std::uint64_t sum[2] = {0, 0};
            for (std::size_t blk = 0; blk < r.group->size(); ++blk) {
                const std::vector<sm::ForceResult> per = r.group->driver(blk).forces("f", fixed_r);
                REQUIRE(per.size() == 2);
                for (std::size_t j = 0; j < 2; ++j) {
                    const auto it = links.per_block[blk].find(static_cast<std::uint32_t>(j + 1));
                    const std::uint64_t want = it == links.per_block[blk].end() ? 0u : it->second;
                    INFO("block " << blk << ", body " << j + 1);
                    CHECK(per[j].links == want);
                    sum[j] += per[j].links;
                }
            }
            for (std::size_t j = 0; j < 2; ++j) CHECK(sum[j] == a[j].links);
        }
    }
    return tally;
}

}

TEST_CASE("force across cuts: D2Q9 18 x 16 on an unequal 2 x 2 partition, 40 steps, both wall densities") {
    for (const bool local : {false, true}) {
        const FCase fc{"d2q9", {18, 16, 1}, {std::vector<std::uint32_t>{7}, std::vector<std::uint32_t>{6}, {}}, local, 20261118u, 40};
        const Tally t = run_force(fc, sm::GeometryFault::none, false);
        CHECK(t.steps == 41);
        CHECK(t.equal_steps == t.steps);
    }
}

TEST_CASE("force across cuts: D3Q19 12 x 10 x 8 ball on 2 x 2 x 2 unequal blocks, local, 20 steps") {
    const FCase fc{"d3q19", {12, 10, 8}, {std::vector<std::uint32_t>{6}, std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{4}}, true, 20261118u, 20};
    const Tally t = run_force(fc, sm::GeometryFault::none, false);
    CHECK(t.equal_steps == t.steps);
}

TEST_CASE("block-local lever arm: with the origin forced to 0 the force stays equal and the torque differs at some step") {
    const FCase fc{"d2q9", {18, 16, 1}, {std::vector<std::uint32_t>{7}, std::vector<std::uint32_t>{6}, {}}, false, 20261118u, 12};
    const Tally t = run_force(fc, sm::GeometryFault::block_local_lever, true);
    CHECK(t.force_equal_steps == t.steps);
    CHECK(t.torque_differs_steps > 0);
    CHECK(t.equal_steps < t.steps);
}

TEST_CASE("the id list is distributed with the entries of the ghost cells (periodic wrap), local indices ascending") {
    const FCase fc{"d2q9", {18, 16, 1}, {std::vector<std::uint32_t>{7}, std::vector<std::uint32_t>{6}, {}}, false, 20261118u, 0};
    Rig r(force_cfg(fc), partition_of(fc));
    const f19::Geometry g = make_geometry(fc);
    r.write("celltype", words_from_codes(r.single->built.registry, codes_of(r.single->built.registry, g)));
    r.write("rho", turbolbm_m09b::bytes_of(g.hs.rho));
    r.write("u", turbolbm_m09b::bytes_of(std::vector<float>(g.hs.u.begin(), g.hs.u.begin() + static_cast<std::ptrdiff_t>(2 * g.cells()))));
    const std::vector<std::uint64_t> cells = g.body_cells();
    std::vector<std::uint32_t> ids;
    for (const std::uint64_t n : cells) ids.push_back(g.body[static_cast<std::size_t>(n)]);
    std::vector<std::byte> payload(ids.size() * sizeof(std::uint32_t));
    std::memcpy(payload.data(), ids.data(), payload.size());
    r.group->set_sparse_list("body_id", cells, payload);
    r.single->drv.set_sparse_list("body_id", cells, payload);
    r.setup();

    const dm::Partition& part = r.group->partition();
    std::size_t ghost_entries = 0;
    for (std::uint32_t b = 0; b < part.blocks().size(); ++b) {
        std::vector<std::uint64_t> want_cells;
        std::vector<std::uint32_t> want_ids;
        for (std::uint64_t n = 0; n < part.blocks()[b].cells_padded(); ++n) {
            const auto gc = part.global_of(b, n);
            if (!gc) continue;
            const std::size_t gi = (*gc)[0] + static_cast<std::size_t>(fc.box[0]) * ((*gc)[1] + static_cast<std::size_t>(fc.box[1]) * (*gc)[2]);
            if (g.body[gi] == 0u) continue;
            want_cells.push_back(n);
            want_ids.push_back(g.body[gi]);
            ghost_entries += part.is_owned(b, n) ? 0u : 1u;
        }
        const sm::RawState st = r.group->driver(b).raw_state();
        INFO("block " << b);
        REQUIRE(st.user_lists.size() == 1);
        CHECK(st.user_lists[0].field == "body_id");
        CHECK(st.user_lists[0].cells == want_cells);
        std::vector<std::byte> got;
        for (const auto& f : st.fields)
            if (f.first == "body_id") got = f.second;
        std::vector<std::byte> want_payload(want_ids.size() * sizeof(std::uint32_t));
        std::memcpy(want_payload.data(), want_ids.data(), want_payload.size());
        CHECK(got == want_payload);
    }
    CHECK(ghost_entries > 0);
}
