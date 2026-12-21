#include <doctest/doctest.h>

#include <functional>
#include <string>

#include "../../common/m17a_support.hpp"
#include "base/error.hpp"
#include "restart/restart_rig.hpp"
#include "sim_core/m12b_rig.hpp"

using namespace turbolbm_m18;

TEST_CASE("raw_state refuses a sparse field that is not checkpointed: Configuration") {
    turbolbm_m17a::TempTree tmp("l1sparsederived");
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    turbolbm_m17a::add_test_modules(reg, tmp, false, false, false, true);
    sm::BuiltModel built = sm::build_model(be::test_device(), reg, turbolbm_m17a::config("d3q19", {8, 6, 4}, {"test.sparse_derived"}));
    const md::FieldSpec* f = built.registry.fields.find("probe_d");
    REQUIRE(f != nullptr);
    CHECK((f->kind == md::FieldKind::sparse));
    CHECK((f->persistence != md::Persistence::checkpointed));
    sm::Driver drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), sm::DriverOptions{});
    drv.setup();
    try {
        (void)drv.raw_state();
        FAIL_CHECK("expected a turbolbm::Error, none thrown");
    } catch (const turbolbm::Error& e) {
        CHECK((e.kind() == turbolbm::ErrorKind::Configuration));
    }
}
