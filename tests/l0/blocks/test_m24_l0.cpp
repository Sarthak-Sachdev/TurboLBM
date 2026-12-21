#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "../sim_scheduler/fixture_m12a.hpp"
#include "base/error.hpp"
#include "domain/partition.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/driver.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm::model {
using Offset = std::array<int, 3>;
int exchange_offset_code(const Offset&);
}

namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace dm = turbolbm::domain;
using namespace turbolbm_test_m12a;

TEST_CASE("offset code: domain::offset_code equals model::exchange_offset_code for all 27 offsets") {
    int seen = 0;
    for (int oz = -1; oz <= 1; ++oz)
        for (int oy = -1; oy <= 1; ++oy)
            for (int ox = -1; ox <= 1; ++ox) {
                const md::Offset o{ox, oy, oz};
                const int hand = (ox + 1) + 3 * (oy + 1) + 9 * (oz + 1);
                CAPTURE(ox);
                CAPTURE(oy);
                CAPTURE(oz);
                CHECK(dm::offset_code(o) == hand);
                CHECK(md::exchange_offset_code(o) == hand);
                CHECK(dm::offset_code(o) == md::exchange_offset_code(o));
                ++seen;
            }
    CHECK(seen == 27);
    CHECK(dm::offset_code({0, 0, 0}) == 13);
}

namespace {

md::ModelConfig lattice_config(const std::string& lattice, md::BlockGeometry block) {
    md::ModelConfig cfg = six_modules(md::WallMode::one_step);
    cfg.modules[0] = "lattice." + lattice;
    cfg.block = block;
    return cfg;
}

bool configuration_refused(const md::ModuleRegistry& reg, const md::ModelConfig& cfg) {
    try {
        (void)md::build_registry(md::resolve(reg, cfg), cfg);
    } catch (const turbolbm::Error& e) {
        return e.kind() == turbolbm::ErrorKind::Configuration;
    }
    return false;
}

bool accepted(const md::ModuleRegistry& reg, const md::ModelConfig& cfg) {
    try {
        const md::ActiveSet active = md::resolve(reg, cfg);
        (void)md::build_registry(active, cfg);
        (void)md::assemble(reg, cfg);
    } catch (const turbolbm::Error&) {
        return false;
    }
    return true;
}

}

TEST_CASE("a 3D lattice on a block one cell thick along a split z axis; a 2D lattice split along z is refused") {
    const md::ModuleRegistry reg = load_modules();
    SUBCASE("geometry: one cell thick along a split z axis is a legal block") {
        const md::BlockGeometry g{{4, 4, 1}, {false, false, true}, 1};
        std::array<std::uint32_t, 3> padded{};
        REQUIRE_NOTHROW(padded = g.padded());
        CHECK(padded == std::array<std::uint32_t, 3>{4, 4, 3});
        CHECK(g.cells_padded() == 48);
        CHECK(g.index(1, 2, 1) == 1u + 4u * (2u + 4u * 1u));
    }
    SUBCASE("D3Q19 on 4 x 4 x 1 owned cells, z split, halo 1: accepted") {
        CHECK(accepted(reg, lattice_config("d3q19", md::BlockGeometry{{4, 4, 1}, {false, false, true}, 1})));
    }
    SUBCASE("D3Q19 on 1 x 4 x 4 owned cells, x split: accepted") {
        CHECK(accepted(reg, lattice_config("d3q19", md::BlockGeometry{{1, 4, 4}, {true, false, false}, 1})));
    }
    SUBCASE("D2Q9 with halo on x only: accepted, padded extents 6 x 4 x 1") {
        const md::BlockGeometry g{{4, 4, 1}, {true, false, false}, 1};
        CHECK(g.padded() == std::array<std::uint32_t, 3>{6, 4, 1});
        CHECK(accepted(reg, lattice_config("d2q9", g)));
    }
    SUBCASE("D2Q9 with halo on x and y: accepted") {
        CHECK(accepted(reg, lattice_config("d2q9", md::BlockGeometry{{5, 4, 1}, {true, true, false}, 1})));
    }
    SUBCASE("D2Q9 split along z: refused by the lattice dimension (turbolbm::Error)") {
        const md::ModelConfig cfg = lattice_config("d2q9", md::BlockGeometry{{4, 4, 1}, {false, false, true}, 1});
        CHECK_FALSE(accepted(reg, cfg));
        CHECK(configuration_refused(reg, cfg));
    }
}

TEST_CASE("plain flow on a split block: the schedule has exactly the exchange points") {
    const md::ModuleRegistry reg = load_modules();
    md::ModelConfig cfg = six_modules(md::WallMode::one_step);
    cfg.block = md::BlockGeometry{{6, 5, 4}, {true, true, true}, 1};
    const sm::ProgramGraph graph = sm::program_graph(reg, cfg);
    const auto exchanges = [](const std::vector<sm::ScheduledPass>& passes) {
        std::vector<std::string> x;
        for (const sm::ScheduledPass& p : passes)
            if (p.role == sm::PassRole::exchange) x.push_back(pass_text(p));
        return x;
    };
    SUBCASE("finalisation: cell types, prepared moments, populations (three records, in this order)") {
        const sm::Schedule s = sm::make_schedule(graph);
        CHECK(exchanges(s.setup) == std::vector<std::string>{"X{celltype:kind}", "X{rho,u}", "X{f/ddf}"});
    }
    SUBCASE("every step class has one exchange point: the population slots; rho and u only where a consumer reads their halo") {
        const sm::Schedule s = sm::make_schedule(graph);
        for (const char* cls : {"lean", "writing"}) {
            INFO("class " << cls);
            CHECK(exchanges(s.step_class(cls).passes) == std::vector<std::string>{"X{f/ddf}"});
        }
        const sm::Schedule h = sm::make_schedule(graph, sm::ScheduleOptions{{"rho", "u"}});
        CHECK(exchanges(h.step_class("writing+halo").passes) == std::vector<std::string>{"X{f/ddf,rho,u}"});
        CHECK(exchanges(h.step_class("lean").passes) == std::vector<std::string>{"X{f/ddf}"});
    }
}

TEST_CASE("segments: the new options and the segment record default to the earlier behaviour") {
    const sm::DriverOptions o;
    CHECK_FALSE(o.segments);
    CHECK(o.origin == std::array<std::int32_t, 3>{0, 0, 0});
    CHECK((o.geometry_fault == sm::GeometryFault::none));
    CHECK((sm::GeometryFault::refile_owned_only != sm::GeometryFault::none));
    const sm::Segment seg;
    CHECK(seg.exchange == nullptr);
    CHECK(seg.t == 0);
    CHECK(seg.parity.empty());
    const sm::BlockGroupConfig c;
    CHECK((c.fault == sm::ExchangeFault::none));
    const sm::ExchangeCounters k;
    CHECK(k.points == 0);
    CHECK(k.messages == 0);
    CHECK(k.bytes == 0);
}
