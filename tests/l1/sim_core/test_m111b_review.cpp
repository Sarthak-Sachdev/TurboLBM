#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "sim_core/m111b_rig.hpp"

using namespace turbolbm_m111b;

namespace {

std::vector<std::byte>* raw_f(sm::RawState& s) {
    for (auto& f : s.fields)
        if (f.first == "f") return &f.second;
    return nullptr;
}

void put_nan(std::vector<std::byte>& buf, md::Elem e, std::uint64_t idx) {
    if (e == md::Elem::f32) {
        const std::uint32_t v = 0x7FC00000u;
        std::memcpy(buf.data() + idx * 4, &v, 4);
    } else {
        const std::uint16_t v = 0x7E00u;
        std::memcpy(buf.data() + idx * 2, &v, 2);
    }
}

}

TEST_CASE("the cells checked are the updated cells: NaN in the populations of a wall cell gives an ok report") {
    for (const std::size_t pi : {std::size_t{0}, std::size_t{1}}) {
        const Program& p = programs()[pi];
        INFO("program " << std::string(p.label));
        Prog prog(flow_config(p));
        const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec(p.lattice));
        std::uint64_t wall = hs.n_cells, upd = hs.n_cells;
        for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
            if (!hs.updated(n) && wall == hs.n_cells) wall = n;
            if (hs.updated(n) && upd == hs.n_cells) upd = n;
        }
        REQUIRE(wall < hs.n_cells);
        REQUIRE(upd < hs.n_cells);
        std::unique_ptr<sm::Driver> drv = prog.driver(options(0));
        prog.load(*drv, hs);
        drv->setup();
        drv->run(5, "lean");
        const sm::RawState st = drv->raw_state();
        const unsigned parity = 5u % 2u;
        std::set<std::uint64_t> mine, others;
        for (int k = 0; k < hs.L->q; ++k) mine.insert(md::load_address(hs.block, *hs.L, wall, k, parity));
        for (std::uint64_t n = 0; n < hs.n_cells; ++n)
            if (hs.updated(n))
                for (int k = 0; k < hs.L->q; ++k) others.insert(md::load_address(hs.block, *hs.L, n, k, parity));
        std::vector<std::uint64_t> only;
        for (const std::uint64_t a : mine)
            if (others.count(a) == 0) only.push_back(a);
        REQUIRE_MESSAGE(!only.empty(), "the wall cell loads only elements that updated cells load too: the case has nothing to edit");

        sm::RawState bad = st;
        std::vector<std::byte>* f = raw_f(bad);
        REQUIRE(f != nullptr);
        for (const std::uint64_t a : only) put_nan(*f, p.storage, a);
        REQUIRE_NOTHROW(drv->restore(bad));
        const sm::HealthReport r = drv->check_health();
        expect_report(r, mirror_of(hs, drv->incoming("f"), kDefaultLimit), 5u);
        CHECK(r.ok());
        CHECK(r.invalid == 0u);
        CHECK(r.fast == 0u);

        sm::RawState bad2 = st;
        f = raw_f(bad2);
        for (int k = 0; k < hs.L->q; ++k) put_nan(*f, p.storage, md::load_address(hs.block, *hs.L, upd, k, parity));
        REQUIRE_NOTHROW(drv->restore(bad2));
        const sm::HealthReport r2 = drv->check_health();
        CHECK_FALSE(r2.ok());
        CHECK(r2.invalid >= 1u);
        CHECK(r2.first_invalid.has_value());
    }
}

TEST_CASE("injections at an even and an odd step, directly and after a restore on a set with shifted phase, are found with the right count and step") {
    for (const std::size_t pi : {std::size_t{0}, std::size_t{2}}) {
        const Program& p = programs()[pi];
        Prog prog(flow_config(p));
        const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec(p.lattice));
        const std::vector<std::size_t> upd = updated_cells(hs);
        const std::size_t N = static_cast<std::size_t>(hs.n_cells);
        const std::size_t c = upd[upd.size() / 2];
        for (const std::uint8_t phase : {std::uint8_t{0}, std::uint8_t{1}})
            for (const std::uint64_t T : {std::uint64_t{4}, std::uint64_t{5}}) {
                INFO("program " << std::string(p.label) << ", phase " << int(phase) << ", step " << T);
                sm::RawState st;
                {
                    std::unique_ptr<sm::Driver> a = prog.driver_phase(options(0), phase);
                    prog.load(*a, hs);
                    a->setup();
                    a->run(T, "lean");
                    st = a->raw_state();
                }
                REQUIRE(st.step == T);
                std::unique_ptr<sm::Driver> drv = prog.driver_phase(options(1), phase);
                REQUIRE_NOTHROW(drv->restore(st));
                const std::vector<float> base = drv->incoming("f");
                {
                    const sm::HealthReport r = drv->check_health();
                    expect_report(r, mirror_of(hs, base, kDefaultLimit), T);
                    CHECK(r.ok());
                }
                std::vector<float> v = base;
                v[3 * N + c] = std::numeric_limits<float>::quiet_NaN();
                drv->write_incoming("f", v);
                const sm::HealthReport r = drv->check_health();
                CHECK(r.step == T);
                CHECK(r.invalid == 1u);
                CHECK(r.fast == 0u);
                CHECK(r.first_invalid == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c)));
                expect_report(r, mirror_of(hs, drv->incoming("f"), kDefaultLimit), T);
                if (p.storage != md::Elem::f32) continue;
                const Thrown t = run_and_finish(*drv, 1);
                REQUIRE(t.thrown);
                CHECK((t.kind == turbolbm::ErrorKind::Numerical));
                REQUIRE(drv->health_failure().has_value());
                CHECK(drv->health_failure()->step == T + 1);
                CHECK(drv->health_failure()->invalid >= 1u);
            }
    }
}

TEST_CASE("a check still pending is dropped by setup() and by a restore, and decoded by raw_state()") {
    Prog prog(flow_config(programs()[0]));
    const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec("d2q9"));
    const std::vector<std::size_t> upd = updated_cells(hs);
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    const std::size_t c = upd[upd.size() / 3];
    enum class After { setup, restore, raw_state };
    for (const After after : {After::setup, After::restore, After::raw_state}) {
        const std::string label = after == After::setup ? "setup()" : (after == After::restore ? "restore()" : "raw_state()");
        INFO("then " << label);
        std::unique_ptr<sm::Driver> drv = prog.driver(options(10));
        prog.load(*drv, hs);
        drv->setup();
        const sm::RawState good = drv->raw_state();
        drv->run(3, "lean");
        std::vector<float> inc = drv->incoming("f");
        inc[3 * N + c] = std::numeric_limits<float>::quiet_NaN();
        drv->write_incoming("f", inc);
        const Thrown in_run = catch_error([&] { drv->run(7, "lean"); });
        MESSAGE("m111b pending check: device '" << std::string(be::test_device().info().name) << "', then " << label << ": run(7) " << std::string(in_run.thrown ? "raised the numerical error" : "returned with the check pending"));
        if (in_run.thrown) CHECK((in_run.kind == turbolbm::ErrorKind::Numerical));
        if (after == After::raw_state) {
            if (in_run.thrown) {
                MESSAGE("the error was raised inside run on this device: the raw_state variant only checks the failure of the driver");
                CHECK(drv->health_failure().has_value());
                continue;
            }
            const Thrown t = catch_error([&] { (void)drv->raw_state(); });
            REQUIRE(t.thrown);
            CHECK((t.kind == turbolbm::ErrorKind::Numerical));
            CHECK(t.what.rfind("[ARCH-30] health check at step 10 failed on block 0: ", 0) == 0);
            REQUIRE(drv->health_failure().has_value());
            CHECK(drv->health_failure()->step == 10u);
            continue;
        }
        if (after == After::setup) {
            prog.load(*drv, hs);
            CHECK_NOTHROW(drv->setup());
        } else {
            CHECK_NOTHROW(drv->restore(good));
        }
        CHECK_FALSE(drv->health_failure().has_value());
        const Thrown t = run_and_finish(*drv, 25);
        CHECK_FALSE(t.thrown);
        CHECK(drv->step() == 25u);
        CHECK_FALSE(drv->health_failure().has_value());
        CHECK(drv->check_health().ok());
    }
}

TEST_CASE("the constructor refuses reduce_work_group 0, 3 and 512 when the program has the health module") {
    Prog prog(flow_config(programs()[0]));
    for (const std::uint32_t L : {0u, 3u, 512u}) {
        INFO("reduce_work_group " << L);
        const Thrown t = catch_error([&] { std::unique_ptr<sm::Driver> d = prog.driver(options(1000, kDefaultLimit, L)); });
        REQUIRE(t.thrown);
        CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
        CHECK(t.what.rfind("ARCH-33", 0) == 0);
        CHECK(t.what.find("reduce_work_group") != std::string::npos);
        CHECK(t.what.find(std::to_string(L)) != std::string::npos);
    }
    for (const std::uint32_t L : {1u, 2u, 128u, 256u}) {
        INFO("reduce_work_group " << L);
        CHECK_NOTHROW([&] { std::unique_ptr<sm::Driver> d = prog.driver(options(1000, kDefaultLimit, L)); }());
    }
}

TEST_CASE("check_health is refused while cell types are stale, as sum_incoming is") {
    turbolbm_m13b::Row row{turbolbm_m13b::lat_spec("d3q19"), Coll::srt, md::Elem::f32, md::WallMode::one_step};
    row.moving = true;
    md::ModelConfig cfg = turbolbm_m13b::config_of(row, "streaming.inplace");
    cfg.modules.push_back("observe.health");
    Prog prog(cfg);
    const HostState hs = turbolbm_m13b::make_state(row.lat, turbolbm_m13b::fractions_of(row));
    std::unique_ptr<sm::Driver> drv = prog.driver(options(1000));
    prog.load(*drv, hs);
    drv->setup();
    drv->run(2, "lean");
    REQUIRE_NOTHROW((void)drv->check_health());
    const std::string prefix = "[ARCH-47] cell types written after setup(); call setup() again";
    const md::BitGroup* kind = prog.built().registry.celltypes.find("kind");
    REQUIRE(kind != nullptr);
    std::vector<std::byte> words = drv->read_field("celltype");
    const std::size_t eb = md::elem_bytes(prog.built().registry.celltypes.elem());
    const std::uint32_t wall = kind->code("wall");
    for (const std::size_t n : {5u, 77u, 300u}) std::memcpy(&words[n * eb], &wall, eb);
    CHECK_NOTHROW(drv->write_field("celltype", words));
    for (int attempt = 0; attempt < 2; ++attempt) {
        INFO("attempt " << attempt);
        const Thrown t = catch_error([&] { (void)drv->check_health(); });
        REQUIRE(t.thrown);
        CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
        CHECK(t.what.rfind(prefix, 0) == 0);
    }
    CHECK_NOTHROW(drv->setup());
    CHECK_NOTHROW((void)drv->check_health());
}
