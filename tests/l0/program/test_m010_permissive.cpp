#include <ostream>

#include <doctest/doctest.h>

#include <string>

#include "../modules_core/modules_root.hpp"
#include "backend/backend.hpp"
#include "backend/cache.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/bench/bench.hpp"

namespace md = turbolbm::model;
namespace be = turbolbm::backend;

namespace {

md::ModelConfig six(bool deterministic) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "output.fields"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.flavours = {md::Flavour::lean};
    cfg.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{2.0 / 7.0}, false};
    cfg.deterministic = deterministic;
    return cfg;
}

bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

}

TEST_CASE("permissive build: the program text carries FP_CONTRACT ON only when deterministic is false") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const std::string strict = md::assemble(reg, six(true)).text;
    const std::string permissive = md::assemble(reg, six(false)).text;
    CHECK(has(strict, "#pragma OPENCL FP_CONTRACT OFF"));
    CHECK_FALSE(has(strict, "FP_CONTRACT ON"));
    CHECK(has(permissive, "#pragma OPENCL FP_CONTRACT ON"));
    CHECK_FALSE(has(permissive, "FP_CONTRACT OFF"));

    md::ModelConfig untouched = six(true);
    untouched.deterministic = md::ModelConfig{}.deterministic;
    CHECK(md::ModelConfig{}.deterministic == true);
    CHECK(md::assemble(reg, untouched).text == strict);
    CHECK(strict != permissive);
}

TEST_CASE("permissive build: the backend options add the permissive flags and drop correctly rounded division") {
    be::DeviceInfo with_cr;
    with_cr.cr_div_sqrt = true;
    be::BuildOptions strict, loose;
    loose.deterministic = false;

    const std::string a = be::build_option_string(with_cr, strict);
    CHECK(has(a, "-cl-fp32-correctly-rounded-divide-sqrt"));
    CHECK_FALSE(has(a, "-cl-mad-enable"));
    CHECK_FALSE(has(a, "-cl-fast-relaxed-math"));

    const std::string b = be::build_option_string(with_cr, loose);
    CHECK(has(b, "-cl-mad-enable -cl-fast-relaxed-math"));
    CHECK_FALSE(has(b, "-cl-fp32-correctly-rounded-divide-sqrt"));
    CHECK(has(b, "-cl-std=CL1.2"));
}

TEST_CASE("permissive build: make_config sets deterministic false for fastmath_f32 (and fastmath_f16s), true for every other case") {
    for (const turbolbm::sim::bench::CaseSpec& c : turbolbm::sim::bench::case_list()) {
        INFO("case " << c.name);
        const md::ModelConfig cfg = turbolbm::sim::bench::make_config(c, 16, md::LaunchShape::linear);
        CHECK(cfg.deterministic == !c.fast_math);
        CHECK(c.fast_math == (c.name.rfind("fastmath_", 0) == 0));
    }
}
