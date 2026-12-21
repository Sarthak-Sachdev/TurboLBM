#include <doctest/doctest.h>

#include "../../../l2/blocks/blocks_rig.hpp"
#include "../m312_rig.hpp"
#include "sim/api/engine.hpp"

namespace {

namespace sa = turbolbm::sim::api;
namespace md2 = turbolbm::model;
namespace be2 = turbolbm::backend;

md2::ModelConfig group_config(const std::array<std::uint32_t, 3>& shape) {
    turbolbm_api::ModuleFlags mf;
    md2::ModelConfig cfg;
    cfg.modules = turbolbm_api::module_list(mf);
    cfg.storage["f"] = md2::Elem::f32;
    cfg.wall = md2::WallMode::one_step;
    cfg.f16s = md2::F16sVariant::software;
    cfg.flavours = {md2::Flavour::lean, md2::Flavour::writing, md2::Flavour::moments_only};
    cfg.block = md2::BlockGeometry{shape, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md2::ParamValue{{turbolbm_api::omega_of(0.1)}, false};
    return cfg;
}

}

TEST_CASE("device_infos of a group on one device") {
    namespace ar = turbolbm_api;
    ar::out_dir("io25_device_infos_one_device");
    be2::Device* devs[1] = {&be2::test_device()};
    const std::array<std::uint32_t, 3> shape{8, 8, 4};
    {
        std::unique_ptr<sa::Engine> eng = sa::make_engine({2, 2, 1}, {true, true, true}, std::span<be2::Device* const>(devs, 1), ar::modules(), group_config(shape), turbolbm::sim::DriverOptions{});
        const auto infos = eng->device_infos();
        CHECK(infos.size() == 1);
    }
    const ar::fs::path dir = ar::out_dir("io25_device_infos_one_device_run");
    {
        ar::ol::Simulation s(m312::opts_b({8, 8, 4}, {2, 2, 1}));
        s.output_fields((dir / "out").string(), {"rho"}, 1000);
        s.run(2);
    }
    const toml::table m = ar::read_toml(dir / "out" / "run_manifest.toml");
    const toml::array* devices = m["device"].as_array();
    REQUIRE(devices != nullptr);
    CHECK(devices->size() == 1);
    const toml::array* blocks = (*devices)[0].as_table() != nullptr ? (*devices)[0].as_table()->get("blocks")->as_array() : nullptr;
    REQUIRE_MESSAGE(blocks != nullptr, "the [[device]] table has no array `blocks`");
    std::vector<std::int64_t> listed;
    for (const toml::node& n : *blocks) listed.push_back(n.value_or(std::int64_t{-1}));
    CHECK(listed == std::vector<std::int64_t>{0, 1, 2, 3});
}

TEST_CASE("device_infos of a group on two devices" * doctest::test_suite("devices2")) {
    turbolbm_m26::DeviceSet ds = turbolbm_m26::select_devices();
    if (!ds.ok()) {
        MESSAGE("skipped: " << ds.reason << " (set TURBOLBM_TEST_DEVICES to two device names)");
        return;
    }
    const std::array<std::uint32_t, 3> shape{8, 8, 4};
    std::unique_ptr<sa::Engine> eng = sa::make_engine({2, 1, 1}, {true, true, true}, std::span<be2::Device* const>(ds.ptrs.data(), ds.ptrs.size()), turbolbm_api::modules(), group_config(shape), turbolbm::sim::DriverOptions{});
    CHECK(eng->device_infos().size() == 2);
}
