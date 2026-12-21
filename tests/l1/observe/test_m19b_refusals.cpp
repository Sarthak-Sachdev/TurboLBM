#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "force_rig.hpp"
#include "sim_core/m12b_rig.hpp"

using namespace turbolbm_m19b;

namespace {

sm::ForceBody by_id(std::uint32_t id, std::optional<std::array<double, 3>> R = std::nullopt) {
    sm::ForceBody b;
    b.id = id;
    b.R = R;
    return b;
}
sm::ForceBody by_user(std::uint32_t user, std::optional<std::array<double, 3>> R = std::nullopt) {
    sm::ForceBody b;
    b.user = user;
    b.R = R;
    return b;
}

template <class F>
bool throws_invalid(F&& f, const std::string& prefix = "") {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        INFO("message: " << e.what());
        return e.kind() == turbolbm::ErrorKind::InvalidArgument && std::string(e.what()).rfind(prefix, 0) == 0;
    }
    return false;
}

template <class F>
std::string message_of(F&& f, turbolbm::ErrorKind kind) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        CHECK((e.kind() == kind));
        return e.what();
    }
    FAIL_CHECK("expected a turbolbm::Error, none thrown");
    return {};
}

bool same_results(const std::vector<sm::ForceResult>& a, const std::vector<sm::ForceResult>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t j = 0; j < a.size(); ++j) {
        if (a[j].links != b[j].links || a[j].step != b[j].step) return false;
        for (std::size_t k = 0; k < 12; ++k)
            if (!(a[j].raw[k] == b[j].raw[k])) return false;
    }
    return true;
}

m13::Row row_of(bool local) {
    m13::Row row{m13::lat_spec("d2q9"), m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
    row.moving = true;
    row.local = local;
    row.pressure = true;
    return row;
}

}

TEST_CASE("refusals and transfers: Driver::forces of the program with observe.force and observe.body_ids") {
    const m13::Row row = row_of(true);
    const Geometry g = box_geometry(row.lat, true);
    ForceSide side(force_config(row, "streaming.inplace"));
    side.load(g);
    const std::array<double, 3> centre = {11.5, 9.5, 0.0};

    CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_id(1)}); }, "CORE-23: forces() before setup()"));
    side.drv->setup();
    const std::vector<sm::ForceBody> three = {by_id(1), by_id(2), by_user(1, centre)};
    const std::vector<sm::ForceResult> base = side.drv->forces("f", three);
    REQUIRE(base.size() == 3);
    CHECK(base[0].links > 0);

    {
        be::Device& dev = be::test_device();
        const be::TransferStats t0 = dev.transfer_stats();
        const std::vector<sm::ForceResult> r = side.drv->forces("f", three);
        const be::TransferStats t1 = dev.transfer_stats();
        CHECK(t1.to_host_bytes - t0.to_host_bytes == 672u);
        CHECK(t1.to_device_bytes - t0.to_device_bytes == 0u);
        CHECK(same_results(r, base));
        const std::vector<sm::ForceBody> one = {by_id(2)};
        const be::TransferStats t2 = dev.transfer_stats();
        (void)side.drv->forces("f", one);
        const be::TransferStats t3 = dev.transfer_stats();
        CHECK(t3.to_host_bytes - t2.to_host_bytes == 224u);
        CHECK(t3.to_device_bytes - t2.to_device_bytes == 0u);
    }

    CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{sm::ForceBody{}}); }));
    CHECK(throws_invalid([&] { sm::ForceBody b = by_id(1); b.user = 1; (void)side.drv->forces("f", std::vector<sm::ForceBody>{b}); }));
    CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_user(4, centre)}); }));
    CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_user(1)}); }, "CORE-24: a body selected by the user group needs R"));
    CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_id(7)}); }, "CORE-24: body 7 has no listed cell"));
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_id(1, std::array<double, 3>{nan, 1.0, 0.0})}); }, "CORE-24"));
    CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_user(1, std::array<double, 3>{1.0, inf, 0.0})}); }, "CORE-24"));
    CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_user(1, std::array<double, 3>{1.0, 1.0, 0.5})}); }, "CORE-24"));
    {
        const std::vector<sm::ForceResult> r = side.drv->forces("f", std::vector<sm::ForceBody>{by_id(7, centre)});
        REQUIRE(r.size() == 1);
        CHECK(r[0].links == 0);
        for (std::size_t k = 0; k < 12; ++k) CHECK(r[0].raw[k] == turbolbm::Fixed128{});
    }
    CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_id(1), by_user(1), by_id(7)}); }, "CORE-24: a body selected by the user group needs R"));
    CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_id(1), by_id(7), by_user(1)}); }, "CORE-24: body 7 has no listed cell"));
    CHECK(same_results(side.drv->forces("f", three), base));
    CHECK(side.drv->step() == 0);

    side.drv->run(1, "lean");
    REQUIRE(side.drv->step() == 1);
    const std::vector<sm::ForceResult> good = side.drv->forces("f", three);
    {
        const std::vector<std::byte> raw = side.drv->read_field("f");
        std::size_t cell = 0;
        int dir = 0;
        for (std::size_t n = 0; n < g.cells() && dir == 0; ++n) {
            if (g.hs.kind[n] != m13::Kind::fluid) continue;
            for (int i = 1; i < g.hs.L->q; ++i) {
                const std::uint64_t nb = md::neighbour_index(g.hs.block, *g.hs.L, n, i);
                if (g.body[nb] == 1u && g.hs.wall_link(n, i)) {
                    cell = n;
                    dir = i;
                    break;
                }
            }
        }
        REQUIRE(dir != 0);
        const std::uint64_t at = md::outgoing_address(g.hs.block, *g.hs.L, md::WallMode::one_step, cell, dir, 1u, true);
        const std::size_t N = g.cells();
        REQUIRE(raw.size() == static_cast<std::size_t>(g.hs.L->q) * N * sizeof(float));
        for (const float bad : {1e30f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -1e30f}) {
            INFO("population " << bad << " at cell " << cell << ", direction " << dir);
            std::vector<std::byte> corrupt = raw;
            std::memcpy(&corrupt[static_cast<std::size_t>(at) * sizeof(float)], &bad, sizeof(float));
            side.drv->write_field("f", corrupt);
            const std::vector<float> view = side.drv->outgoing("f");
            REQUIRE((view[static_cast<std::size_t>(dir) * N + cell] == bad || std::isnan(bad)));
            if (std::isnan(bad)) REQUIRE(std::isnan(view[static_cast<std::size_t>(dir) * N + cell]));
            CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_id(1)}); }, "ARCH-33"));
            const std::string m = message_of([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_id(2), by_id(1)}); }, turbolbm::ErrorKind::InvalidArgument);
            CHECK(m.rfind("ARCH-33", 0) == 0);
            CHECK(m.find("force_f") != std::string::npos);
            CHECK(m.find("(body 1)") != std::string::npos);
            const std::string m0 = message_of([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_id(1)}); }, turbolbm::ErrorKind::InvalidArgument);
            CHECK(m0.find("(body 0)") != std::string::npos);
            side.drv->write_field("f", raw);
            CHECK(same_results(side.drv->forces("f", three), good));
        }
        CHECK_NOTHROW(side.drv->run(1, "lean"));
        CHECK(side.drv->step() == 2);
    }

    {
        const std::vector<std::uint64_t> cells = g.body_cells();
        std::vector<std::uint32_t> ids;
        for (const std::uint64_t n : cells) ids.push_back(g.body[static_cast<std::size_t>(n)]);
        std::vector<std::byte> payload(ids.size() * 4);
        std::memcpy(payload.data(), ids.data(), payload.size());
        CHECK(throws_invalid([&] { side.drv->set_sparse_list("outlet_u_prev", {}, {}); }, "ARCH-47: field 'outlet_u_prev' has no user-written list"));
        CHECK(throws_invalid([&] { side.drv->set_sparse_list("rho", {}, {}); }, "ARCH-47: field 'rho' has no user-written list"));
        CHECK(throws_invalid([&] { side.drv->set_sparse_list("no_such_field", {}, {}); }));
        const std::uint64_t N = g.cells();
        const std::string m_order = message_of([&] { side.drv->set_sparse_list("body_id", {3, 9, 7, 20}, std::vector<std::byte>(16)); }, turbolbm::ErrorKind::InvalidArgument);
        CHECK(m_order.find("2") != std::string::npos);
        CHECK(throws_invalid([&] { side.drv->set_sparse_list("body_id", {5, 5}, std::vector<std::byte>(8)); }));
        const std::string m_range = message_of([&] { side.drv->set_sparse_list("body_id", {1, N}, std::vector<std::byte>(8)); }, turbolbm::ErrorKind::InvalidArgument);
        CHECK(m_range.find("1") != std::string::npos);
        CHECK(throws_invalid([&] { side.drv->set_sparse_list("body_id", {1, 2}, std::vector<std::byte>(7)); }));
        CHECK(throws_invalid([&] { side.drv->set_sparse_list("body_id", {1, 2}, std::vector<std::byte>(12)); }));
        side.new_driver();
        side.load(g);
        CHECK(throws_invalid([&] { side.drv->set_sparse_list("body_id", {3, 9, 7, 20}, std::vector<std::byte>(16)); }));
        side.drv->setup();
        CHECK(same_results(side.drv->forces("f", three), base));

        side.new_driver();
        side.load(g, false);
        std::vector<std::uint64_t> only2;
        std::vector<std::uint32_t> ids2;
        for (const std::uint64_t n : cells)
            if (g.body[static_cast<std::size_t>(n)] == 2u) {
                only2.push_back(n);
                ids2.push_back(2u);
            }
        std::vector<std::byte> payload2(ids2.size() * 4);
        std::memcpy(payload2.data(), ids2.data(), payload2.size());
        side.drv->set_sparse_list("body_id", only2, payload2);
        side.drv->set_sparse_list("body_id", cells, payload);
        side.drv->setup();
        CHECK(same_results(side.drv->forces("f", three), base));

        side.new_driver();
        side.load(g, false);
        side.drv->setup();
        CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_id(1)}); }, "CORE-24: body 1 has no listed cell"));
        const std::vector<sm::ForceResult> none = side.drv->forces("f", std::vector<sm::ForceBody>{by_id(1, centre)});
        CHECK(none[0].links == 0);

        side.new_driver();
        side.load(g, false);
        std::size_t fluid = 0;
        while (g.hs.kind[fluid] != m13::Kind::fluid) ++fluid;
        std::vector<std::uint64_t> bad_cells = {cells.front(), static_cast<std::uint64_t>(fluid)};
        std::sort(bad_cells.begin(), bad_cells.end());
        const std::array<std::uint32_t, 3> xyz = g.coord(fluid);
        const std::string m_class = message_of([&] {
            side.drv->set_sparse_list("body_id", bad_cells, std::vector<std::byte>(8));
            side.drv->setup();
        }, turbolbm::ErrorKind::Configuration);
        CHECK(m_class.find("[ARCH-47] sparse field 'body_id': listed cell (" + std::to_string(xyz[0]) + ", " + std::to_string(xyz[1]) + ", " + std::to_string(xyz[2]) + ") is not of class") != std::string::npos);
        CHECK(m_class.find("kind:wall | kind:moving_wall") != std::string::npos);
    }
}

TEST_CASE("refusals of Driver::forces: an id without observe.body_ids, a program without observe.force") {
    const m13::Row row{m13::lat_spec("d2q9"), m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    const Geometry g = walled_geometry(row.lat);
    const std::array<double, 3> centre = {11.5, 9.5, 0.0};
    {
        ForceSide side(force_config(row, "streaming.inplace", false));
        side.load(g, false);
        side.drv->setup();
        CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_id(3)}); }, "CORE-23: body id 3 needs module observe.body_ids"));
        const std::vector<sm::ForceResult> r = side.drv->forces("f", std::vector<sm::ForceBody>{by_user(1, centre)});
        REQUIRE(r.size() == 1);
        CHECK(r[0].links > 0);
    }
    {
        ForceSide side(m13::config_of(row, "streaming.inplace"));
        side.load(g, false);
        side.drv->setup();
        CHECK(throws_invalid([&] { (void)side.drv->forces("f", std::vector<sm::ForceBody>{by_user(1, centre)}); }, "CORE-23: the program has no force pass for set 'f' (module observe.force)"));
        CHECK_NOTHROW((void)side.drv->incoming("f"));
    }
}

TEST_CASE("forces and set_sparse_list inside a consumer callback are refused") {
    const m13::Row row{m13::lat_spec("d3q19"), m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    md::ModelConfig cfg = force_config(row, "streaming.inplace");
    turbolbm_m12b::Rig rig(m13::modules(), cfg, turbolbm_m12b::Sched::computed, false);
    rig.drv.setup();
    rig.drv.run(2, "lean");
    {
        const sm::ForceBody b = by_user(1, std::array<double, 3>{5.5, 4.5, 3.5});
        REQUIRE_NOTHROW((void)rig.drv.forces("f", std::vector<sm::ForceBody>{b}));
    }
    std::vector<std::string> forces_messages, list_messages;
    std::vector<turbolbm::ErrorKind> forces_kinds, list_kinds;
    sm::Consumer cons;
    cons.name = "force_refuser";
    cons.fields = {"rho"};
    cons.start = 0;
    cons.every = 1;
    cons.on_sample = [&](sm::Driver& d, std::uint64_t) {
        try {
            (void)d.forces("f", std::vector<sm::ForceBody>{by_user(1, std::array<double, 3>{5.5, 4.5, 3.5})});
            forces_kinds.push_back(turbolbm::ErrorKind::Internal);
            forces_messages.push_back("");
        } catch (const turbolbm::Error& e) {
            forces_kinds.push_back(e.kind());
            forces_messages.push_back(e.what());
        }
        try {
            d.set_sparse_list("body_id", {}, {});
            list_kinds.push_back(turbolbm::ErrorKind::Internal);
            list_messages.push_back("");
        } catch (const turbolbm::Error& e) {
            list_kinds.push_back(e.kind());
            list_messages.push_back(e.what());
        }
    };
    rig.drv.add_consumer(cons);
    rig.drv.run(3);
    REQUIRE(!forces_kinds.empty());
    for (std::size_t i = 0; i < forces_kinds.size(); ++i) {
        INFO("sample " << i << ", forces: " << forces_messages[i] << "; set_sparse_list: " << list_messages[i]);
        CHECK((forces_kinds[i] == turbolbm::ErrorKind::InvalidArgument));
        CHECK(forces_messages[i].find("IO-14") != std::string::npos);
        CHECK((list_kinds[i] == turbolbm::ErrorKind::InvalidArgument));
        CHECK(list_messages[i].find("IO-14") != std::string::npos);
    }
    CHECK(rig.drv.step() == 5);
    CHECK_NOTHROW((void)rig.drv.forces("f", std::vector<sm::ForceBody>{by_user(1, std::array<double, 3>{5.5, 4.5, 3.5})}));
}
