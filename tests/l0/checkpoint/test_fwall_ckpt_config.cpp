#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "base/error.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"

namespace {

namespace md = turbolbm::model;
namespace ck = turbolbm::sim::ckpt;

md::ModelConfig cfg(std::vector<std::string> extra) {
    md::ModelConfig c;
    c.modules = {"lattice.d2q9", "streaming.inplace", "boundary.wall", "collision.trt", "force.uniform", "output.fields", "observe.force"};
    c.modules.insert(c.modules.end(), extra.begin(), extra.end());
    c.storage["f"] = md::Elem::f32;
    c.wall = md::WallMode::one_step;
    c.flavours = {md::Flavour::lean, md::Flavour::writing};
    c.block = md::BlockGeometry{{64, 32, 1}, {false, false, false}, 0};
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = md::ParamValue{{1.7}, false};
    return c;
}

std::string refusal(const md::ModelConfig& loaded, const md::ModelConfig& current, const md::ModuleRegistry* reg) {
    try {
        if (reg) ck::check_same_config(loaded, current, *reg);
        else ck::check_same_config(loaded, current);
    } catch (const turbolbm::Error& e) {
        return e.what();
    }
    return "";
}

}

TEST_CASE("check_same_config ignores observe.force_wall and refuses every other module difference") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig stored = cfg({});
    const md::ModelConfig derived = cfg({"observe.force_wall"});
    const std::vector<const md::ModuleRegistry*> regs = {nullptr, &reg};
    for (const md::ModuleRegistry* r : regs) {
        INFO(std::string(r ? "with the registry" : "without the registry"));
        CHECK(refusal(stored, derived, r).empty());
        CHECK(refusal(derived, stored, r).empty());
        CHECK(refusal(derived, derived, r).empty());
        md::ModelConfig no_force = stored;
        no_force.modules.pop_back();
        CHECK(refusal(no_force, derived, r).find("modules") != std::string::npos);
        CHECK(refusal(stored, cfg({"observe.force_wall", "observe.sums"}), r).find("modules") != std::string::npos);
        CHECK(refusal(stored, cfg({"observe.body_ids"}), r).find("modules") != std::string::npos);
        CHECK(refusal(cfg({"observe.body_ids"}), cfg({"observe.force_wall"}), r).find("modules") != std::string::npos);
    }
}
