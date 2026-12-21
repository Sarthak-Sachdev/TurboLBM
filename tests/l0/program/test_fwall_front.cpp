#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <string>

#include "../modules_core/modules_root.hpp"
#include "../../common/test_devices.hpp"
#include "model/assembler/assembler.hpp"
#include "model/modules/registry.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/api/impl.hpp"

namespace {

namespace ol = turbolbm;

ol::Options fw_options() {
    ol::Options o;
    o.shape = {16, 12, 8};
    o.lattice = "D3Q19";
    o.collision.kind = "SRT";
    o.collision.viscosity = 0.05;
    o.devices = turbolbm_test::test_devices();
    return o;
}

ol::ShapeSpec sphere(double x, double y, double z, double r) {
    ol::ShapeSpec s;
    s.type = "Sphere";
    s.args["center"] = {x, y, z};
    s.args["radius"] = {r};
    return s;
}

bool has(const turbolbm::model::ModelConfig& c, const std::string& m) { return std::find(c.modules.begin(), c.modules.end(), m) != c.modules.end(); }

}

TEST_CASE("front end: observe.force_wall exactly with a force body, no moving body and no refinement") {
    turbolbm::model::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    {
        ol::Simulation s(fw_options());
        s.geometry_add(sphere(6, 6, 4, 2.5), "wall", std::nullopt, true);
        const turbolbm::model::ModelConfig c = ol::SimulationTestAccess::impl(s).build_config();
        CHECK(has(c, "observe.force"));
        CHECK(has(c, "observe.force_wall"));
        CHECK(turbolbm::model::assemble(reg, c).text.find("KERNEL void fwall_f(") != std::string::npos);
    }
    {
        ol::Simulation s(fw_options());
        s.geometry_add(sphere(4, 6, 4, 2.0), "wall", std::nullopt, true);
        ol::Motion m;
        m.times = {0.0, 100.0};
        m.position = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
        s.geometry_add_moving(sphere(11, 6, 4, 2.0), m, false);
        const turbolbm::model::ModelConfig c = ol::SimulationTestAccess::impl(s).build_config();
        CHECK(has(c, "observe.force"));
        CHECK(has(c, "body.moving"));
        CHECK_FALSE(has(c, "observe.force_wall"));
        CHECK_NOTHROW((void)turbolbm::model::assemble(reg, c));
    }
    {
        ol::Simulation s(fw_options());
        s.geometry_add(sphere(6, 6, 4, 2.0), "wall", std::nullopt, true);
        s.add_refinement({8, 2, 2}, {14, 10, 6});
        const turbolbm::model::ModelConfig c = ol::SimulationTestAccess::impl(s).build_config();
        CHECK(has(c, "observe.force"));
        CHECK_FALSE(has(c, "observe.force_wall"));
    }
    {
        ol::Simulation s(fw_options());
        s.geometry_add(sphere(6, 6, 4, 2.0), "wall");
        const turbolbm::model::ModelConfig c = ol::SimulationTestAccess::impl(s).build_config();
        CHECK_FALSE(has(c, "observe.force"));
        CHECK_FALSE(has(c, "observe.force_wall"));
    }
}
