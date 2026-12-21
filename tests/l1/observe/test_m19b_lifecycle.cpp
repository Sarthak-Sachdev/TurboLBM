#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "force_rig.hpp"

using namespace turbolbm_m19b;

namespace {

sm::ForceBody by_id(std::uint32_t id) {
    sm::ForceBody b;
    b.id = id;
    return b;
}

md::ModelConfig config() {
    m13::Row row{m13::lat_spec("d2q9"), m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
    row.moving = true;
    row.eq = true;
    md::ModelConfig cfg = force_config(row, "streaming.inplace");
    cfg.modules.push_back("observe.sums");
    return cfg;
}

bool same_results(const std::vector<sm::ForceResult>& a, const std::vector<sm::ForceResult>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t j = 0; j < a.size(); ++j) {
        if (a[j].links != b[j].links || a[j].step != b[j].step || !(a[j].R == b[j].R)) return false;
        for (std::size_t k = 0; k < 12; ++k)
            if (!(a[j].raw[k] == b[j].raw[k])) return false;
    }
    return true;
}

template <class F>
bool throws_with(F&& f, const std::string& text = "ARCH-47") {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        INFO("message: " << e.what());
        return std::string(e.what()).find(text) != std::string::npos;
    }
    return false;
}

std::pair<std::vector<std::uint64_t>, std::vector<std::byte>> other_list(const Geometry& g) {
    const std::size_t E = g.body_cells().size();
    std::vector<std::uint64_t> cells;
    for (std::size_t n = g.cells(); n-- > 0 && cells.size() < E;)
        if (g.hs.kind[n] == m13::Kind::wall || g.hs.kind[n] == m13::Kind::moving_wall) cells.push_back(n);
    std::reverse(cells.begin(), cells.end());
    std::vector<std::uint32_t> ids(cells.size(), 1u);
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<std::uint32_t>(i % 2) + 1u;
    std::vector<std::byte> payload(ids.size() * 4);
    std::memcpy(payload.data(), ids.data(), payload.size());
    return {cells, payload};
}

}

TEST_CASE("the user lists belong to the raw state: restore into the same driver after the list was replaced, and into a fresh driver") {
    const Geometry g = box_geometry(m13::lat_spec("d2q9"), false);
    ForceSide side(config());
    side.load(g);
    side.drv->setup();
    side.drv->run(2, "lean");
    const sm::RawState st = side.drv->raw_state();
    REQUIRE(!st.user_lists.empty());
    const std::vector<sm::ForceBody> bodies = {by_id(1), by_id(2)};
    const std::vector<sm::ForceResult> res0 = side.drv->forces("f", bodies);
    const std::vector<std::byte> payload0 = side.drv->read_field("body_id");
    REQUIRE(res0[0].links > 0);

    const auto [cells2, payload2] = other_list(g);
    REQUIRE(cells2.size() == g.body_cells().size());
    REQUIRE(!(cells2 == g.body_cells()));
    side.drv->set_sparse_list("body_id", cells2, payload2);
    side.drv->setup();
    const std::vector<sm::ForceResult> replaced = side.drv->forces("f", std::vector<sm::ForceBody>{by_id(1), by_id(2)});
    CHECK_FALSE(same_results(replaced, std::vector<sm::ForceResult>{res0[0], res0[1]}));
    side.drv->restore(st);
    CHECK(side.drv->step() == 2);
    CHECK(same_results(side.drv->forces("f", bodies), res0));
    CHECK(side.drv->read_field("body_id") == payload0);

    {
        ForceSide fresh(config());
        fresh.drv->restore(st);
        CHECK(fresh.drv->step() == 2);
        CHECK(same_results(fresh.drv->forces("f", bodies), res0));
        CHECK(fresh.drv->read_field("body_id") == payload0);
    }

    {
        sm::RawState bad = st;
        REQUIRE(bad.user_lists[0].cells.size() >= 2);
        std::swap(bad.user_lists[0].cells[0], bad.user_lists[0].cells[1]);
        CHECK_THROWS_AS(side.drv->restore(bad), turbolbm::Error);
        CHECK(side.drv->step() == 2);
        CHECK(same_results(side.drv->forces("f", bodies), res0));
        sm::RawState far = st;
        far.user_lists[0].cells.back() = g.cells() + 7;
        CHECK_THROWS_AS(side.drv->restore(far), turbolbm::Error);
        CHECK(side.drv->step() == 2);
        CHECK(same_results(side.drv->forces("f", bodies), res0));
        CHECK(side.drv->read_field("body_id") == payload0);
    }
}

TEST_CASE("a list written after setup() marks the lists stale; the calls, the sums and the forces are refused until setup() or a restore") {
    const Geometry g = box_geometry(m13::lat_spec("d2q9"), false);
    ForceSide side(config());
    side.load(g);
    side.drv->setup();
    const sm::RawState st = side.drv->raw_state();
    const std::vector<sm::ForceBody> bodies = {by_id(1)};
    const std::vector<sm::ForceResult> res0 = side.drv->forces("f", bodies);
    const std::vector<std::uint64_t> cells = g.body_cells();
    std::vector<std::uint32_t> ids;
    for (const std::uint64_t n : cells) ids.push_back(g.body[static_cast<std::size_t>(n)]);
    std::vector<std::byte> payload(ids.size() * 4);
    std::memcpy(payload.data(), ids.data(), payload.size());

    side.drv->set_sparse_list("body_id", cells, payload);
    CHECK_NOTHROW(side.drv->run(1, "lean"));
    CHECK_NOTHROW((void)side.drv->forces("f", bodies));
    side.drv->setup();

    const auto [cells2, payload2] = other_list(g);
    auto refuse_all = [&] {
        CHECK(throws_with([&] { side.drv->run(1, "lean"); }));
        CHECK(throws_with([&] { (void)side.drv->incoming("f"); }));
        CHECK(throws_with([&] { (void)side.drv->outgoing("f"); }));
        CHECK(throws_with([&] { (void)side.drv->raw_state(); }));
        CHECK(throws_with([&] { side.drv->change_cells({}, {}); }));
        CHECK(throws_with([&] { (void)side.drv->sum_incoming("f"); }));
        CHECK(throws_with([&] { (void)side.drv->forces("f", bodies); }));
    };
    side.drv->set_sparse_list("body_id", cells2, payload2);
    refuse_all();
    refuse_all();
    side.drv->setup();
    CHECK_NOTHROW(side.drv->run(1, "lean"));
    CHECK_NOTHROW((void)side.drv->forces("f", bodies));
    CHECK_NOTHROW((void)side.drv->sum_incoming("f"));

    side.drv->set_sparse_list("body_id", cells, payload);
    refuse_all();
    side.drv->restore(st);
    CHECK(same_results(side.drv->forces("f", bodies), res0));
    CHECK_NOTHROW((void)side.drv->sum_incoming("f"));

    {
        const md::BitGroup* kind = side.built->registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        std::vector<std::byte> words = side.drv->read_field("celltype");
        const std::size_t eb = md::elem_bytes(side.built->registry.celltypes.elem());
        std::size_t fluid = 0;
        while (g.hs.kind[fluid] != m13::Kind::fluid) ++fluid;
        const std::uint32_t wall = kind->code("wall");
        std::memcpy(&words[fluid * eb], &wall, eb);
        side.drv->write_field("celltype", words);
        CHECK(throws_with([&] { (void)side.drv->forces("f", bodies); }));
        side.drv->setup();
        CHECK_NOTHROW((void)side.drv->forces("f", bodies));
    }
}

TEST_CASE("setup warning: a body with an equilibrium-boundary neighbour; strict policy; restore") {
    const m13::LatSpec lat = m13::lat_spec("d2q9");
    const Geometry plain = box_geometry(lat, false);
    Geometry g = plain;
    std::size_t pick = g.cells();
    for (std::size_t n = 0; n < g.cells() && pick == g.cells(); ++n) {
        if (g.hs.kind[n] != m13::Kind::fluid) continue;
        bool touches = false, other = false;
        for (int k = 1; k < g.hs.L->q; ++k) {
            const std::uint64_t nb = md::neighbour_index(g.hs.block, *g.hs.L, n, k);
            if (g.hs.kind[nb] == m13::Kind::fluid) continue;
            if (g.body[nb] == 1u) touches = true;
            else other = true;
        }
        if (touches && !other) pick = n;
    }
    REQUIRE(pick < g.cells());
    set_cell(g, pick, m13::Kind::equilibrium, 0u, 0u);
    g.hs.rho[pick] = 1.0f;

    auto records = [](sm::Driver& d) {
        std::vector<turbolbm::sim::Warning> r;
        for (const auto& w : d.warning_records())
            if (w.requirement == "CORE-23") r.push_back(w);
        return r;
    };
    {
        ForceSide side(config());
        side.load(plain);
        side.drv->setup();
        CHECK(records(*side.drv).empty());
    }
    sm::RawState st;
    {
        ForceSide side(config());
        side.load(g);
        side.drv->setup();
        const auto r = records(*side.drv);
        REQUIRE(r.size() == 1);
        CHECK(r[0].subject.find("1") != std::string::npos);
        st = side.drv->raw_state();
    }
    {
        sm::DriverOptions strict;
        strict.checks = sm::CheckPolicy::strict;
        ForceSide side(config(), strict);
        side.load(g);
        CHECK(throws_with([&] { side.drv->setup(); }, "CORE-23"));
    }
    {
        sm::DriverOptions strict;
        strict.checks = sm::CheckPolicy::strict;
        ForceSide side(config(), strict);
        REQUIRE_NOTHROW(side.drv->restore(st));
        CHECK(records(*side.drv).size() == 1);
    }
}
