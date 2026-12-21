#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <string>

#include "reference/pair_rig.hpp"

using namespace turbolbm_m13b;

namespace {

struct Pick {
    bool found = false;
    std::uint32_t n = 0;
};

md::ModelConfig cube_config(const char* streaming_module, std::uint32_t n) {
    md::ModelConfig cfg = config_of(Row{lat_spec("d3q19"), Coll::srt, md::Elem::f32, md::WallMode::one_step}, streaming_module);
    cfg.block = md::BlockGeometry{{n, n, n}, {false, false, false}, 0};
    return cfg;
}

md::ModelRegistry registry_of(const char* streaming_module, std::uint32_t n) {
    md::ModelConfig cfg = cube_config(streaming_module, n);
    for (const md::Flavour f : {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only})
        if (std::find(cfg.flavours.begin(), cfg.flavours.end(), f) == cfg.flavours.end()) cfg.flavours.push_back(f);
    md::ActiveSet active = md::resolve(modules(), cfg.modules);
    return md::build_registry(active, cfg);
}

Pick pick_cube(const be::DeviceInfo& info) {
    Pick p;
    const double per_cell = 4.0 * 19;
    std::uint32_t n = static_cast<std::uint32_t>(std::cbrt(static_cast<double>(info.max_alloc) / per_cell)) + 2;
    for (; n >= 8; --n) {
        const md::ModelRegistry in = registry_of("streaming.inplace", n);
        const md::ModelRegistry two = registry_of("streaming.two_array", n);
        const std::uint64_t one_copy = in.fields.buffer_bytes("f");
        if (one_copy <= info.max_alloc && 2 * one_copy > info.max_alloc && in.fields.footprint_bytes() <= info.mem_bytes && two.fields.footprint_bytes() <= info.mem_bytes) {
            p.found = true;
            p.n = n;
            return p;
        }
    }
    return p;
}

struct Limits {
    std::uint32_t n = 0;
    std::uint64_t mem = 0, max_alloc = 0;
    bool real = false;
};

Limits limits_for(const be::DeviceInfo& info, bool force_fallback) {
    Limits l;
    l.mem = info.mem_bytes;
    const Pick p = force_fallback ? Pick{} : pick_cube(info);
    if (p.found) {
        l.n = p.n;
        l.max_alloc = info.max_alloc;
        l.real = true;
    } else {
        l.n = 16;
        l.max_alloc = 2 * registry_of("streaming.inplace", l.n).fields.buffer_bytes("f") - 1;
    }
    MESSAGE("MEM-18 device path: " << std::string(l.real ? "real device limits" : "synthetic max_alloc (fallback)") << ", cube " << l.n << ", memory " << l.mem << ", max_alloc " << l.max_alloc);
    return l;
}

void expect_refusal(const std::string& what, std::uint64_t buffer, std::uint64_t max_alloc) {
    CHECK(what.find("MEM-18") != std::string::npos);
    CHECK(what.find(std::to_string(buffer)) != std::string::npos);
    CHECK(what.find(std::to_string(max_alloc)) != std::string::npos);
}

void refusal_case(bool force_fallback) {
    be::Device& dev = be::test_device();
    const be::DeviceInfo& info = dev.info();
    INFO("device " << info.name << ", memory " << info.mem_bytes << ", max_alloc " << info.max_alloc);
    const Limits l = limits_for(info, force_fallback);
    const md::ModelRegistry two = registry_of("streaming.two_array", l.n);
    const std::uint64_t buffer = 2 * two.fields.buffer_bytes("f");
    REQUIRE(buffer > l.max_alloc);

    SUBCASE("the registry with the limits of the path") {
        try {
            two.fields.check_fits(l.mem, l.max_alloc);
            CHECK_MESSAGE(false, "no refusal: the two-copy buffer of " << buffer << " bytes passed the check against max_alloc " << l.max_alloc);
        } catch (const turbolbm::Error& e) {
            CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
            expect_refusal(e.what(), buffer, l.max_alloc);
        }
    }
    if (!l.real) return;
    SUBCASE("build_model through the normal path") {
        std::unique_ptr<sm::BuiltModel> built;
        try {
            built = std::make_unique<sm::BuiltModel>(sm::build_model(dev, modules(), cube_config("streaming.two_array", l.n)));
        } catch (const turbolbm::Error& e) {
            CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
            expect_refusal(e.what(), buffer, l.max_alloc);
            return;
        }
        FAIL("build_model accepted a two-array model whose single buffer of " << buffer << " bytes exceeds max_alloc " << l.max_alloc << " (no Driver is constructed)");
    }
}

void control_case(bool force_fallback) {
    be::Device& dev = be::test_device();
    const be::DeviceInfo& info = dev.info();
    INFO("device " << info.name << ", memory " << info.mem_bytes << ", max_alloc " << info.max_alloc);
    const Limits l = limits_for(info, force_fallback);
    const md::ModelRegistry in = registry_of("streaming.inplace", l.n);
    CHECK(in.fields.find("f")->copies == 1);
    CHECK_NOTHROW(in.fields.check_fits(l.mem, l.max_alloc));
    const md::ModelRegistry two = registry_of("streaming.two_array", l.n);
    CHECK(two.fields.find("f")->copies == 2);
    CHECK(two.fields.footprint_bytes() <= l.mem);
    CHECK(2 * two.fields.buffer_bytes("f") > l.max_alloc);
}

}

TEST_CASE("device: a two-array model whose two-copy population buffer exceeds max_alloc is refused before any allocation (real limits where a cube exists, else synthetic)") { refusal_case(false); }

TEST_CASE("device control: the in-place model of the same grid passes the check (real limits where a cube exists, else synthetic)") { control_case(false); }

TEST_CASE("device fallback forced: synthetic max_alloc of 2 x one copy - 1 on a 16^3 cube, refusal and in-place control, on the real device memory") {
    refusal_case(true);
    control_case(true);
}
