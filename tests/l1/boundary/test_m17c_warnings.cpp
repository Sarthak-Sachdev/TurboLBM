#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "boundary_rig.hpp"
#include "warn_filter.hpp"

using namespace turbolbm_m17c;

static std::vector<std::string> W(const std::vector<std::string>& texts) { return turbolbm_m111a::warn_view(texts, "CORE-19"); }

namespace {

using Cell = std::array<std::uint32_t, 3>;
using Vel = std::array<float, 3>;

const Vel kHot = {0.3f, 0.3f, 0.282843f};
Vel scaled_to(double magnitude) {
    const double s = magnitude / std::sqrt(0.3 * 0.3 + 0.3 * 0.3 + 0.282843 * 0.282843);
    return {static_cast<float>(0.3 * s), static_cast<float>(0.3 * s), static_cast<float>(0.282843 * s)};
}

struct Scenario {
    std::vector<Cell> fluid;
    Vel fluid_u;
    Cell moving, equilibrium;
    Vel moving_u, equilibrium_u;
};

m13::HostState state_of(const m13::LatSpec& lat, const Scenario& s) {
    m13::HostState hs = m13::make_state(lat, m13::Fractions{0.0, 0.0, 0.0});
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    auto put = [&](const Cell& c, const Vel& v) {
        const std::size_t n = static_cast<std::size_t>(hs.block.owned_index(c[0], c[1], c[2]));
        for (std::size_t a = 0; a < 3; ++a) hs.u[a * N + n] = v[a];
        return n;
    };
    for (const Cell& c : s.fluid) put(c, s.fluid_u);
    hs.kind[put(s.moving, s.moving_u)] = m13::Kind::moving_wall;
    hs.kind[put(s.equilibrium, s.equilibrium_u)] = m13::Kind::equilibrium;
    return hs;
}

std::string text(const char* label, int count, const Cell& first) {
    return std::string("[CORE-19] ") + label + ": |u| > 0.5 in " + std::to_string(count) + " cell(s), first at (" + std::to_string(first[0]) + ", " + std::to_string(first[1]) + ", " +
           std::to_string(first[2]) + ")";
}

m13::Row row_of(const m13::LatSpec& lat) { return boundary_row(lat, md::WallMode::one_step, false, true); }

}

TEST_CASE("velocity warnings: three classes, one text each with count and first cell, strict policy refuses") {
    const m13::LatSpec lat = m13::lat_spec("d3q19");
    const Cell fluid_a = {5, 7, 2}, moving = {9, 2, 5}, equilibrium = {2, 4, 6};
    const Cell low = {10, 1, 0}, high = {2, 5, 1};

    SUBCASE("one cell of each class at |u| = 0.51: the three texts, in the order fluid, moving wall, equilibrium") {
        const m13::HostState hs = state_of(lat, Scenario{{fluid_a}, kHot, moving, equilibrium, kHot, kHot});
        m13::Side side(m13::config_of(row_of(lat), "streaming.inplace"));
        side.load(hs);
        side.drv->setup();
        const std::vector<std::string> expected = {text("initial velocity", 1, fluid_a), text("moving-wall velocity", 1, moving), text("equilibrium-boundary velocity", 1, equilibrium)};
        CHECK(W(side.drv->warnings()) == expected);
    }
    SUBCASE("two fluid cells above the limit: count 2, the first is the cell of the lower index") {
        const m13::HostState hs = state_of(lat, Scenario{{high, low}, kHot, moving, equilibrium, Vel{0.05f, 0.0f, 0.0f}, Vel{0.0f, 0.05f, 0.0f}});
        m13::Side side(m13::config_of(row_of(lat), "streaming.inplace"));
        side.load(hs);
        side.drv->setup();
        CHECK(W(side.drv->warnings()) == std::vector<std::string>{text("initial velocity", 2, low)});
    }
    SUBCASE("a velocity of 0.49 in every class: no warning") {
        const Vel v = scaled_to(0.49);
        const m13::HostState hs = state_of(lat, Scenario{{fluid_a}, v, moving, equilibrium, v, v});
        m13::Side side(m13::config_of(row_of(lat), "streaming.inplace"));
        side.load(hs);
        side.drv->setup();
        CHECK(W(side.drv->warnings()).empty());
    }
    SUBCASE("only the moving wall and the equilibrium cell above the limit: their texts alone") {
        const m13::HostState hs = state_of(lat, Scenario{{}, Vel{0.0f, 0.0f, 0.0f}, moving, equilibrium, kHot, kHot});
        m13::Side side(m13::config_of(row_of(lat), "streaming.inplace"));
        side.load(hs);
        side.drv->setup();
        CHECK(W(side.drv->warnings()) == std::vector<std::string>{text("moving-wall velocity", 1, moving), text("equilibrium-boundary velocity", 1, equilibrium)});
    }
    SUBCASE("a fluid cell at exactly |u| = 0.5 does not warn (the limit is strict)") {
        const m13::HostState hs = state_of(lat, Scenario{{fluid_a}, Vel{0.5f, 0.0f, 0.0f}, moving, equilibrium, Vel{0.5f, 0.0f, 0.0f}, Vel{0.5f, 0.0f, 0.0f}});
        m13::Side side(m13::config_of(row_of(lat), "streaming.inplace"));
        side.load(hs);
        side.drv->setup();
        CHECK(W(side.drv->warnings()).empty());
    }
    SUBCASE("a model without boundary.moving_wall: a moving_wall cell at 0.51 raises nothing in that class") {
        const m13::HostState hs = state_of(lat, Scenario{{}, Vel{0.0f, 0.0f, 0.0f}, moving, equilibrium, kHot, Vel{0.05f, 0.0f, 0.0f}});
        m13::Row row{lat, m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
        row.eq = true;
        m13::Side side(m13::config_of(row, "streaming.inplace"));
        side.load(hs);
        side.drv->setup();
        CHECK(W(side.drv->warnings()).empty());
    }
    SUBCASE("strict policy: setup() throws a Configuration error, nothing is stepped") {
        const m13::HostState hs = state_of(lat, Scenario{{fluid_a}, kHot, moving, equilibrium, kHot, kHot});
        sm::DriverOptions opt;
        opt.checks = sm::CheckPolicy::strict;
        m13::Side side(m13::config_of(row_of(lat), "streaming.inplace"), md::InitFault::none, opt);
        side.load(hs);
        bool thrown = false;
        try {
            side.drv->setup();
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
            CHECK(std::string(e.what()).rfind("[CORE-19]", 0) == 0u);
        }
        CHECK(thrown);
        CHECK(side.drv->step() == 0u);
    }
}
