#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "restart/restart_rig.hpp"
#include "sim_core/m12b_rig.hpp"

using namespace turbolbm_m18;

TEST_CASE("sum_incoming inside a consumer callback and after cell types written following setup() are refused") {
    turbolbm::model::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    Row row{lat_spec("d3q19"), Coll::srt, md::Elem::f32, md::WallMode::one_step};
    row.moving = true;
    md::ModelConfig cfg = config_of(row, "streaming.inplace");
    cfg.modules.push_back("observe.sums");
    turbolbm_m12b::Rig rig(reg, cfg, turbolbm_m12b::Sched::computed, false);
    rig.drv.setup();
    rig.drv.run(2, "lean");
    REQUIRE_NOTHROW((void)rig.drv.sum_incoming("f"));

    {
        std::vector<std::string> sum_messages;
        std::vector<turbolbm::ErrorKind> sum_kinds, write_kinds;
        sm::Consumer cons;
        cons.name = "sum_refuser";
        cons.fields = {"rho"};
        cons.start = 0;
        cons.every = 1;
        cons.on_sample = [&](sm::Driver& d, std::uint64_t) {
            try {
                (void)d.sum_incoming("f");
                sum_kinds.push_back(turbolbm::ErrorKind::Internal);
                sum_messages.push_back("");
            } catch (const turbolbm::Error& e) {
                sum_kinds.push_back(e.kind());
                sum_messages.push_back(e.what());
            }
            try {
                d.write_incoming("f", std::vector<float>(1, 1.0f));
                write_kinds.push_back(turbolbm::ErrorKind::Internal);
            } catch (const turbolbm::Error& e) {
                write_kinds.push_back(e.kind());
            }
        };
        rig.drv.add_consumer(cons);
        rig.drv.run(3);
        REQUIRE(!sum_kinds.empty());
        for (std::size_t i = 0; i < sum_kinds.size(); ++i) MESSAGE("callback sample " << i << ": kind " << static_cast<int>(sum_kinds[i]) << ", message \"" << sum_messages[i] << "\"");
        for (std::size_t i = 0; i < sum_kinds.size(); ++i) {
            INFO("sample " << i << ", message: " << sum_messages[i]);
            CHECK((sum_kinds[i] == turbolbm::ErrorKind::InvalidArgument));
            CHECK(sum_messages[i].find("IO-14") != std::string::npos);
            CHECK((write_kinds[i] == turbolbm::ErrorKind::InvalidArgument));
        }
        CHECK(rig.drv.step() == 5);
        CHECK_NOTHROW((void)rig.drv.sum_incoming("f"));
    }

    {
        const std::string prefix = "[ARCH-47] cell types written after setup(); call setup() again";
        const md::BitGroup* kind = rig.built.registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        std::vector<std::byte> words = rig.drv.read_field("celltype");
        const std::size_t eb = md::elem_bytes(rig.built.registry.celltypes.elem());
        const std::uint32_t wall = kind->code("wall");
        for (const std::size_t n : {5u, 77u, 300u}) std::memcpy(&words[n * eb], &wall, eb);
        CHECK_NOTHROW(rig.drv.write_field("celltype", words));
        for (int attempt = 0; attempt < 2; ++attempt) {
            INFO("attempt " << attempt);
            try {
                (void)rig.drv.sum_incoming("f");
                FAIL_CHECK("expected a turbolbm::Error, none thrown");
            } catch (const turbolbm::Error& e) {
                CHECK((e.kind() == turbolbm::ErrorKind::InvalidArgument));
                CHECK(std::string(e.what()).rfind(prefix, 0) == 0);
            }
        }
        CHECK_NOTHROW(rig.drv.setup());
        CHECK_NOTHROW((void)rig.drv.sum_incoming("f"));
        CHECK_NOTHROW(rig.drv.run(1, "lean"));
        CHECK_NOTHROW((void)rig.drv.sum_incoming("f"));
    }
}
