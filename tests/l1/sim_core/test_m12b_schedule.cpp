#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "m12b_rig.hpp"

using namespace turbolbm_m12b;

TEST_CASE("parity from the record") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();

    Rig computed(reg, cfg, Sched::computed);
    computed.drv.setup();
    computed.drv.run(7);
    Rig proto(reg, cfg, Sched::prototype);
    proto.drv.setup();
    proto.drv.run(7, "lean");
    const std::vector<float> ic = computed.drv.incoming("f");
    const std::vector<float> ip = proto.drv.incoming("f");
    REQUIRE(ic.size() == 19u * 4096u);
    CHECK(differing(ic, ip) == 0);
    CHECK(differing(computed.drv.read_field("f"), proto.drv.read_field("f")) == 0);
    const std::vector<float> zero(ic.size(), 0.0f);
    CHECK(differing(ic, zero) > 0);

    Rig shifted(reg, cfg, Sched::computed, true, sm::ReadPolicy::automatic, 1);
    shifted.drv.setup();
    shifted.drv.run(3);
    Rig plain(reg, cfg, Sched::computed);
    plain.drv.setup();
    plain.drv.run(3);
    CHECK(differing(shifted.drv.read_field("f"), plain.drv.read_field("f")) >= 1);
    Rig shifted0(reg, cfg, Sched::computed, true, sm::ReadPolicy::automatic, 1);
    shifted0.drv.setup();
    Rig plain0(reg, cfg, Sched::computed);
    plain0.drv.setup();
    const std::vector<std::byte> f_plain0 = plain0.drv.read_field("f");
    CHECK(nonzero(f_plain0) > 0);
    CHECK(differing(shifted0.drv.read_field("f"), f_plain0) == 0);
}

TEST_CASE("exchanges on one block") {
    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());

    SUBCASE("an unsplit block: the record holds exchange points, the driver runs it") {
        const md::ModelConfig cfg = config16();
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        const sm::Schedule s = computed_schedule(reg, built);
        bool has_exchange = false;
        for (const sm::StepClass& c : s.steps)
            for (const sm::ScheduledPass& p : c.passes) has_exchange = has_exchange || p.role == sm::PassRole::exchange;
        CHECK(has_exchange);
        sm::Driver drv(dev, built, s);
        turbolbm_m09b::load_state(drv, built, random_walled_16(built));
        CHECK_NOTHROW(drv.setup());
        CHECK_NOTHROW(drv.run(3));
        CHECK_NOTHROW(drv.run(2, "writing"));
        CHECK(drv.step() == 5);
        CHECK(nonzero(drv.read_field("f")) > 0);
    }
    SUBCASE("an 8x6x4 block split in x with halo 1: the constructor throws Configuration naming the exchange") {
        md::ModelConfig cfg = turbolbm_m09b::core_config({8, 6, 4}, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, true);
        cfg.block = md::BlockGeometry{{8, 6, 4}, {true, false, false}, 1};
        cfg.params["body_force"] = md::ParamValue{{1e-3, -2e-4, 0.0}, false};
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        const sm::Schedule s = computed_schedule(reg, built);
        bool has_exchange = false;
        for (const sm::StepClass& c : s.steps)
            for (const sm::ScheduledPass& p : c.passes) has_exchange = has_exchange || p.role == sm::PassRole::exchange;
        REQUIRE(has_exchange);
        try {
            sm::Driver drv(dev, built, s);
            FAIL("the driver accepted a record with an exchange on a split block");
        } catch (const turbolbm::Error& e) {
            CHECK((e.kind() == turbolbm::ErrorKind::Configuration));
            const std::string what = e.what();
            CHECK(contains(what, "exchange"));
            CHECK(contains(what, "several blocks"));
        }
    }
}
