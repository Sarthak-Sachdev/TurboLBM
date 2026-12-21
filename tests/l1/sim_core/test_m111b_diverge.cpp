#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include "modules_core/m08_output.hpp"
#include "sim_core/m111b_rig.hpp"

using namespace turbolbm_m111b;

namespace {

struct Format {
    const char* name;
    md::Elem elem;
};
const Format kFormats[3] = {{"f32", md::Elem::f32}, {"f16s", md::Elem::f16s}, {"f16c", md::Elem::f16c}};

constexpr std::uint32_t kEdge = 32;

md::ModelConfig shear_config(md::Elem storage, double omega) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d2q9", "streaming.inplace", "boundary.wall", "collision.srt", "output.fields", "observe.health"};
    cfg.storage["f"] = storage;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{{kEdge, kEdge, 1}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{omega}, false};
    return cfg;
}

void diverging_state(std::vector<float>& rho, std::vector<float>& u) {
    const std::size_t N = static_cast<std::size_t>(kEdge) * kEdge;
    rho.assign(N, 1.0f);
    u.assign(2 * N, 0.0f);
    for (std::uint32_t y = 0; y < kEdge; ++y)
        for (std::uint32_t x = 0; x < kEdge; ++x) {
            const std::size_t n = x + static_cast<std::size_t>(kEdge) * y;
            u[n] = (y >= kEdge / 4 && y < 3 * kEdge / 4) ? 0.2f : -0.2f;
            u[N + n] = static_cast<float>(0.01 * std::sin(2.0 * std::numbers::pi * x / kEdge));
        }
}

void shear_wave_state(std::vector<float>& rho, std::vector<float>& u) {
    const std::size_t N = static_cast<std::size_t>(kEdge) * kEdge;
    rho.assign(N, 1.0f);
    u.assign(2 * N, 0.0f);
    for (std::uint32_t y = 0; y < kEdge; ++y)
        for (std::uint32_t x = 0; x < kEdge; ++x) u[x + static_cast<std::size_t>(kEdge) * y] = static_cast<float>(0.5 * std::sin(2.0 * std::numbers::pi * y / kEdge));
}

struct Sample {
    std::uint64_t T = 0;
    double max_speed = 0.0;
    std::uint64_t invalid = 0, fast = 0;
};

void write_csv(const Format& f, const std::vector<Sample>& rows) {
    const std::filesystem::path path = turbolbm_m08::output_dir("m111_health_diverge") / (std::string(f.name) + ".csv");
    std::ofstream out(path);
    out << "# reference steps: first |u| above 1/sqrt(3) at T = 107 in f32, f16s and f16c; first rho <= 0 at 114; first population not below 2 - 2^-11 at 116; "
           "first non-finite value at 173 (f32), 116 (f16s), never (f16c, 3000 steps)\n";
    out << "T,max_speed,invalid,fast,limit\n";
    out.precision(17);
    for (const Sample& r : rows) out << r.T << "," << r.max_speed << "," << r.invalid << "," << r.fast << "," << kDefaultLimit << "\n";
}

}

TEST_CASE("a diverging run stops in every storage format") {
    const double omega = static_cast<double>(static_cast<float>(1.0 / 0.5005));
    std::vector<float> rho, u;
    diverging_state(rho, u);
    std::vector<std::uint64_t> velocity_stops, density_stops;
    for (const Format& fmt : kFormats) {
        INFO("storage " << std::string(fmt.name));
        Prog prog(shear_config(fmt.elem, omega));

        std::vector<Sample> rows;
        std::optional<sm::HealthReport> first;
        {
            std::unique_ptr<sm::Driver> drv = prog.driver(options(1));
            prog.load_fluid(*drv, rho, u);
            drv->setup();
            for (std::uint64_t i = 0; i < 200 && !first; ++i) {
                drv->run(1, "lean");
                const sm::HealthReport r = drv->check_health();
                REQUIRE(r.step == drv->step());
                rows.push_back({r.step, r.max_speed, r.invalid, r.fast});
                if (!r.ok()) first = r;
            }
            REQUIRE(first.has_value());
            CHECK(drv->step() == first->step);
        }
        write_csv(fmt, rows);
        const std::uint64_t T = first->step;
        CHECK(rows.front().max_speed > 0.19);
        CHECK(rows.front().max_speed < 0.21);
        CHECK(T >= 105u);
        CHECK(T <= 109u);
        velocity_stops.push_back(T);
        CHECK(first->fast > 0u);
        CHECK(first->max_speed > 0.0);
        CHECK(first->block == 0u);
        CHECK(first->first_fast.has_value());
        for (std::size_t i = 0; i + 1 < rows.size(); ++i) CHECK(rows[i].fast == 0u);
        for (std::size_t i = 0; i + 1 < rows.size(); ++i) CHECK(rows[i].invalid == 0u);

        {
            std::unique_ptr<sm::Driver> drv = prog.driver(options(1));
            prog.load_fluid(*drv, rho, u);
            drv->setup();
            bool in_run = false;
            const Thrown t = run_and_finish(*drv, 200, &in_run);
            REQUIRE(t.thrown);
            CHECK((t.kind == turbolbm::ErrorKind::Numerical));
            const std::optional<sm::HealthReport> f = drv->health_failure();
            REQUIRE(f.has_value());
            CHECK(f->step == T);
            CHECK(f->invalid == first->invalid);
            CHECK(f->fast == first->fast);
            CHECK(f->first_invalid == first->first_invalid);
            CHECK(f->first_fast == first->first_fast);
            CHECK(std::bit_cast<std::uint64_t>(f->max_speed) == std::bit_cast<std::uint64_t>(first->max_speed));
            CHECK(drv->step() >= T);
            CHECK(drv->step() <= 200u);
            CHECK(t.what == failure_text(*f, kDefaultLimit, drv->step()));
            CHECK(t.what.find("cell(s) with |u| > 0.57735, first at (") != std::string::npos);
            MESSAGE("m111b stop steps: " << std::string(fmt.name) << " device '" << std::string(be::test_device().info().name) << "': velocity stop at T = " << T << " (max |u| " << first->max_speed << ", invalid " << first->invalid << ", fast " << first->fast
                                         << "); thrown in " << std::string(in_run ? "run" : "finish") << " with the driver at step " << drv->step());
        }

        {
            sm::DriverOptions opt = options(1, std::numeric_limits<double>::infinity());
            std::unique_ptr<sm::Driver> drv = prog.driver(opt);
            prog.load_fluid(*drv, rho, u);
            drv->setup();
            drv->run(50, "lean");
            const sm::RawState at50 = drv->raw_state();
            REQUIRE(at50.step == 50u);
            bool in_run = false;
            const Thrown t = run_and_finish(*drv, 200, &in_run);
            REQUIRE(t.thrown);
            CHECK((t.kind == turbolbm::ErrorKind::Numerical));
            const std::optional<sm::HealthReport> f = drv->health_failure();
            REQUIRE(f.has_value());
            const std::uint64_t Tp = f->step;
            CHECK(Tp >= 112u);
            CHECK(Tp <= 116u);
            CHECK(f->invalid == 4u);
            density_stops.push_back(Tp);
            CHECK(f->fast == 0u);
            CHECK_FALSE(f->first_fast.has_value());
            CHECK(f->first_invalid.has_value());
            CHECK(t.what == failure_text(*f, std::numeric_limits<double>::infinity(), drv->step()));
            CHECK(t.what.find("cell(s) with |u| >") == std::string::npos);
            MESSAGE("m111b stop steps: " << std::string(fmt.name) << " device '" << std::string(be::test_device().info().name) << "': stop without velocity limit at T' = " << Tp << " (invalid " << f->invalid << "), thrown in " << std::string(in_run ? "run" : "finish") << " with the driver at step "
                                         << drv->step());
            CHECK(drv->step() >= Tp);

            const std::vector<float> inc = drv->incoming("f");
            CHECK(inc.size() == 9u * kEdge * kEdge);
            CHECK_NOTHROW(drv->restore(at50));
            CHECK_FALSE(drv->health_failure().has_value());
            CHECK(drv->step() == 50u);
            CHECK_NOTHROW(drv->run(10, "lean"));
            CHECK_NOTHROW((void)drv->finish());
            CHECK(drv->step() == 60u);
            const sm::HealthReport r60 = drv->check_health();
            CHECK(r60.ok());
            CHECK(r60.step == 60u);
            CHECK_FALSE(drv->health_failure().has_value());
        }
    }
    REQUIRE(velocity_stops.size() == 3u);
    REQUIRE(density_stops.size() == 3u);
    CHECK(velocity_stops[1] == velocity_stops[0]);
    CHECK(velocity_stops[2] == velocity_stops[0]);
    CHECK(density_stops[1] == density_stops[0]);
    CHECK(density_stops[2] == density_stops[0]);
}

TEST_CASE("a valid shear wave at the stability limit (|u| 0.5, tau 0.8) never stops, in every storage format") {
    std::vector<float> rho, u;
    shear_wave_state(rho, u);
    for (const Format& fmt : kFormats) {
        INFO("storage " << std::string(fmt.name));
        Prog prog(shear_config(fmt.elem, 1.0 / 0.8));
        std::unique_ptr<sm::Driver> drv = prog.driver(options(1));
        prog.load_fluid(*drv, rho, u);
        drv->setup();
        double worst = 0.0;
        for (int chunk = 0; chunk < 20; ++chunk) {
            const Thrown t = run_and_finish(*drv, 100);
            REQUIRE_FALSE(t.thrown);
            const sm::HealthReport r = drv->check_health();
            CHECK(r.ok());
            CHECK(r.invalid == 0u);
            CHECK(r.fast == 0u);
            worst = std::max(worst, r.max_speed);
        }
        CHECK(drv->step() == 2000u);
        CHECK_FALSE(drv->health_failure().has_value());
        CHECK(worst < 0.5 + 1e-3);
        CHECK(worst < kDefaultLimit);
        MESSAGE("m111b valid run: " << std::string(fmt.name) << ": largest speed at the end of a chunk of 100 steps " << worst);
    }
}
