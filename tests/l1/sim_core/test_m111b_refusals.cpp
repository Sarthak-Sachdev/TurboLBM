#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "sim_core/m111b_rig.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m111b;

namespace {

using turbolbm::test::lines_of;

int line_index(const std::vector<std::string>& lines, const std::string& prefix) {
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (lines[i].rfind(prefix, 0) == 0) return static_cast<int>(i);
    return -1;
}

}

TEST_CASE("refusals: check_health() before setup() and in a program without the module") {
    const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec("d2q9"));
    {
        Prog prog(flow_config(programs()[0]));
        std::unique_ptr<sm::Driver> drv = prog.driver(options(1000));
        for (int attempt = 0; attempt < 2; ++attempt) {
            INFO("attempt " << attempt);
            const Thrown t = catch_error([&] { (void)drv->check_health(); });
            REQUIRE(t.thrown);
            CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
            CHECK(t.what == "ARCH-30: check_health() before setup()");
        }
        CHECK_FALSE(drv->health_failure().has_value());
        prog.load(*drv, hs);
        drv->setup();
        CHECK_NOTHROW((void)drv->check_health());
        const sm::HealthReport r = drv->check_health();
        CHECK(r.ok());
        CHECK(r.step == 0u);
    }
    {
        Prog prog(flow_config(programs()[0], false));
        std::unique_ptr<sm::Driver> drv = prog.driver(options(1000));
        prog.load(*drv, hs);
        drv->setup();
        for (int attempt = 0; attempt < 2; ++attempt) {
            INFO("attempt " << attempt);
            const Thrown t = catch_error([&] { (void)drv->check_health(); });
            REQUIRE(t.thrown);
            CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
            CHECK(t.what == "ARCH-30: the program has no health check (module observe.health)");
        }
        const std::uint64_t before = to_host_bytes();
        CHECK_NOTHROW(drv->run(1010, "lean"));
        CHECK_NOTHROW((void)drv->finish());
        CHECK(to_host_bytes() == before);
        CHECK_FALSE(drv->health_failure().has_value());
        CHECK(drv->describe().find("health:") == std::string::npos);
    }
}

TEST_CASE("health_velocity 0, a negative number, NaN or -inf is refused at construction; +inf and small positive values are accepted") {
    Prog prog(flow_config(programs()[0]));
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const double v : {0.0, -0.0, -1.0, -1e-300, nan, -inf}) {
        INFO("health_velocity " << v);
        const Thrown t = catch_error([&] { std::unique_ptr<sm::Driver> d = prog.driver(options(1000, v)); });
        REQUIRE(t.thrown);
        CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
    }
    for (const double v : {inf, 1e-9, 0.5, 5.0}) {
        INFO("health_velocity " << v);
        CHECK_NOTHROW([&] { std::unique_ptr<sm::Driver> d = prog.driver(options(1000, v)); }());
    }
    std::unique_ptr<sm::Driver> drv = prog.driver(options(1000));
    const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec("d2q9"));
    prog.load(*drv, hs);
    CHECK_NOTHROW(drv->setup());
}

TEST_CASE("check_health() inside a consumer callback is refused; outside it works") {
    Prog prog(flow_config(programs()[0]));
    const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec("d2q9"));
    std::unique_ptr<sm::Driver> drv = prog.driver(options(1000), true);
    prog.load(*drv, hs);
    drv->setup();
    std::vector<std::string> messages;
    std::vector<turbolbm::ErrorKind> kinds;
    sm::Consumer cons;
    cons.name = "health_refuser";
    cons.fields = {"rho"};
    cons.start = 0;
    cons.every = 1;
    cons.on_sample = [&](sm::Driver& d, std::uint64_t) {
        try {
            (void)d.check_health();
            kinds.push_back(turbolbm::ErrorKind::Internal);
            messages.push_back("");
        } catch (const turbolbm::Error& e) {
            kinds.push_back(e.kind());
            messages.push_back(e.what());
        }
    };
    drv->add_consumer(cons);
    drv->run(3);
    REQUIRE(!kinds.empty());
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        INFO("sample " << i << ", message: " << messages[i]);
        CHECK((kinds[i] == turbolbm::ErrorKind::InvalidArgument));
        CHECK(messages[i].find("IO-14") != std::string::npos);
    }
    CHECK(drv->step() == 3u);
    CHECK_NOTHROW((void)drv->finish());
    const sm::HealthReport r = drv->check_health();
    CHECK(r.ok());
    CHECK(r.step == 3u);
}

TEST_CASE("check_health() reports a failed state without throwing and leaves the failure of run alone") {
    Prog prog(flow_config(programs()[0]));
    const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec("d2q9"));
    const std::vector<std::size_t> upd = updated_cells(hs);
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    std::unique_ptr<sm::Driver> drv = prog.driver(options(10));
    prog.load(*drv, hs);
    drv->setup();
    drv->run(3, "lean");
    std::vector<float> inc = drv->incoming("f");
    inc[3 * N + upd[upd.size() / 2]] = std::numeric_limits<float>::quiet_NaN();
    drv->write_incoming("f", inc);
    {
        sm::HealthReport r;
        REQUIRE_NOTHROW(r = drv->check_health());
        CHECK_FALSE(r.ok());
        CHECK(r.invalid == 1u);
        CHECK(r.step == 3u);
        CHECK_FALSE(drv->health_failure().has_value());
    }
    const Thrown t = run_and_finish(*drv, 17);
    REQUIRE(t.thrown);
    CHECK((t.kind == turbolbm::ErrorKind::Numerical));
    const std::optional<sm::HealthReport> f = drv->health_failure();
    REQUIRE(f.has_value());
    for (int attempt = 0; attempt < 2; ++attempt) {
        INFO("attempt " << attempt);
        sm::HealthReport r;
        REQUIRE_NOTHROW(r = drv->check_health());
        CHECK_FALSE(r.ok());
        CHECK(r.step == drv->step());
        const std::optional<sm::HealthReport> g = drv->health_failure();
        REQUIRE(g.has_value());
        CHECK(g->step == f->step);
        CHECK(g->invalid == f->invalid);
        CHECK(g->first_invalid == f->first_invalid);
    }
    prog.load(*drv, hs);
    CHECK_NOTHROW(drv->setup());
    CHECK_FALSE(drv->health_failure().has_value());
    CHECK(drv->check_health().ok());
}

TEST_CASE("check_health() after a restore() into a driver that never ran setup()") {
    Prog prog(flow_config(programs()[0]));
    const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec("d2q9"));
    sm::RawState st;
    {
        std::unique_ptr<sm::Driver> a = prog.driver(options(1000));
        prog.load(*a, hs);
        a->setup();
        a->run(7, "lean");
        st = a->raw_state();
    }
    REQUIRE(st.step == 7u);
    std::unique_ptr<sm::Driver> drv = prog.driver(options(1000));
    REQUIRE_NOTHROW(drv->restore(st));
    sm::HealthReport r;
    REQUIRE_NOTHROW(r = drv->check_health());
    CHECK(r.ok());
    CHECK(r.step == 7u);
    CHECK(r.max_speed > 0.0);
    CHECK_FALSE(drv->health_failure().has_value());
    CHECK_NOTHROW(drv->run(5, "lean"));
    CHECK_NOTHROW((void)drv->finish());
    CHECK(drv->check_health().step == 12u);
}

TEST_CASE("describe(): the health line, after the storage line, with the interval, the limit and the size of the partial sums") {
    struct Want {
        std::uint32_t interval;
        double limit;
        std::uint32_t reduce_work_group;
        const char* text;
    };
    const Want wants[] = {{1000, kDefaultLimit, 256, "health: health_f, health_combine every 1000 steps, |u| limit 0.57735, population bound 2 - 2^-11, partial sums 80 bytes"},
                          {1000, kDefaultLimit, 64, "health: health_f, health_combine every 1000 steps, |u| limit 0.57735, population bound 2 - 2^-11, partial sums 320 bytes"},
                          {1000, kDefaultLimit, 1, "health: health_f, health_combine every 1000 steps, |u| limit 0.57735, population bound 2 - 2^-11, partial sums 19200 bytes"},
                          {0, kDefaultLimit, 256, "health: health_f, health_combine every 0 steps, |u| limit 0.57735, population bound 2 - 2^-11, partial sums 80 bytes"},
                          {7, 0.5, 256, "health: health_f, health_combine every 7 steps, |u| limit 0.5, population bound 2 - 2^-11, partial sums 80 bytes"},
                          {1000, std::numeric_limits<double>::infinity(), 256, "health: health_f, health_combine every 1000 steps, |u| limit inf, population bound 2 - 2^-11, partial sums 80 bytes"}};
    for (const std::size_t pi : {std::size_t{0}, std::size_t{1}}) {
        Prog prog(flow_config(programs()[pi]));
        for (const Want& w : wants) {
            INFO("program " << programs()[pi].label << ", interval " << w.interval << ", limit " << w.limit << ", reduce_work_group " << w.reduce_work_group);
            std::unique_ptr<sm::Driver> drv = prog.driver(options(w.interval, w.limit, w.reduce_work_group));
            const std::vector<std::string> lines = lines_of(drv->describe());
            const int at = line_index(lines, "health: ");
            REQUIRE(at >= 0);
            CHECK(lines[static_cast<std::size_t>(at)] == w.text);
            const int storage = line_index(lines, "storage self-test: ");
            if (programs()[pi].storage == md::Elem::f32) {
                CHECK(storage == -1);
            } else {
                REQUIRE(storage >= 0);
                CHECK(storage < at);
            }
        }
    }
    Prog without(flow_config(programs()[0], false));
    std::unique_ptr<sm::Driver> drv = without.driver(options(1000));
    CHECK(line_index(lines_of(drv->describe()), "health: ") == -1);
}
