#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/cache.hpp"
#include "backend/errors.hpp"
#include "backend/probe.hpp"
#include "l1_device.hpp"

using namespace turbolbm::backend;
using turbolbm::ArgType;

namespace {

namespace fs = std::filesystem;

const char* const kBody =
    "KERNEL void put(GLOBAL uint* a) {\n"
    "  if (get_global_id(0) == 0) a[0] = 42u;\n"
    "}\n";

std::string source_for(const std::string& tag) {
    return std::string(portability_prologue()) + "\n/* " + tag + " */\n" + kBody;
}

std::vector<KernelSignature> sigs() { return {{"put", {{"a", ArgType::buffer}}}}; }

std::uint32_t run_put(Program& prog) {
    Device& dev = test_device();
    auto buf = dev.allocate(BufferDesc{16});
    auto q = dev.queue();
    const std::uint32_t zero[4] = {0, 0, 0, 0};
    q->write(*buf, 0, 16, zero);
    Kernel& k = prog.kernel("put");
    k.set("a", *buf);
    Launch l;
    q->launch(k, l).wait();
    std::uint32_t out[4] = {};
    q->read(*buf, 0, 16, out).wait();
    return out[0];
}

}

TEST_CASE("cache: second build comes from the cache") {
    Device& dev = test_device();
    const fs::path dir = fresh_cache_dir("cache_hit");
    const std::string src = source_for("cache_hit");
    const BuildOptions opt;

    auto first = dev.build(src, sigs(), opt);
    CHECK_FALSE(first->from_cache());
    const std::string key = first->cache_key();
    CHECK(key.size() == 32);
    CHECK(fs::exists(dir / (key + ".bin")));
    CHECK(fs::exists(dir / (key + ".log")));
    CHECK(run_put(*first) == 42u);

    const DeviceInfo& info = dev.info();
    CHECK(key == cache_key(CacheKeyInput{info.name, info.driver, info.platform, build_option_string(info, opt),
                                         opt.f16s_variant, src}));

    auto second = dev.build(src, sigs(), opt);
    CHECK(second->from_cache());
    CHECK(second->cache_key() == key);
    CHECK(run_put(*second) == 42u);
}

TEST_CASE("cache: changed option misses") {
    Device& dev = test_device();
    fresh_cache_dir("cache_option");
    const std::string src = source_for("cache_option");

    auto base = dev.build(src, sigs(), BuildOptions{});
    CHECK_FALSE(base->from_cache());

    BuildOptions fast;
    fast.deterministic = false;
    auto other = dev.build(src, sigs(), fast);
    CHECK_FALSE(other->from_cache());
    CHECK(other->cache_key() != base->cache_key());

    BuildOptions soft;
    soft.f16s_variant = "software";
    auto variant = dev.build(src, sigs(), soft);
    CHECK_FALSE(variant->from_cache());
    CHECK(variant->cache_key() != base->cache_key());

    auto changed = dev.build(source_for("cache_option_2"), sigs(), BuildOptions{});
    CHECK_FALSE(changed->from_cache());
    CHECK(dev.build(src, sigs(), BuildOptions{})->from_cache());
}

TEST_CASE("cache: corrupted binary is rebuilt") {
    Device& dev = test_device();
    const fs::path dir = fresh_cache_dir("cache_corrupt");
    const std::string src = source_for("cache_corrupt");

    auto first = dev.build(src, sigs(), BuildOptions{});
    const fs::path bin = dir / (first->cache_key() + ".bin");
    REQUIRE(fs::exists(bin));
    first.reset();
    {
        std::ofstream f(bin, std::ios::binary | std::ios::trunc);
        f << "this is not a device binary";
    }

    std::unique_ptr<Program> again;
    REQUIRE_NOTHROW(again = dev.build(src, sigs(), BuildOptions{}));
    CHECK_FALSE(again->from_cache());
    CHECK(run_put(*again) == 42u);

    again.reset();
    auto third = dev.build(src, sigs(), BuildOptions{});
    CHECK(third->from_cache());
    CHECK(run_put(*third) == 42u);
}

TEST_CASE("build error is reported with module, file and line") {
    Device& dev = test_device();
    fresh_cache_dir("build_error");

    const std::string prologue = std::string(portability_prologue()) + "\n";
    std::uint32_t lines = 0;
    for (char c : prologue) lines += (c == '\n');
    const std::uint32_t first = lines + 1;
    const std::string src = prologue +
                            "KERNEL void bad(GLOBAL float* a) {\n"
                            "  a[0] = undeclared_identifier_xyz;\n"
                            "}\n";

    turbolbm::LineMap map;
    map.add(turbolbm::LineSpan{first, first + 2, turbolbm::Origin{"core.collide", "collide.frag", 40}});
    const std::vector<KernelSignature> bad_sigs{{"bad", {{"a", ArgType::buffer}}}};

    try {
        dev.build(src, bad_sigs, BuildOptions{}, &map);
        FAIL("expected BuildError");
    } catch (const BuildError& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Device);
        CHECK(std::string(e.what()).find("undeclared_identifier_xyz") != std::string::npos);
        CHECK(std::string(e.what()).find("core.collide, collide.frag:41") != std::string::npos);
        CHECK(e.raw_log().find("undeclared_identifier_xyz") != std::string::npos);
    }

    try {
        dev.build(src, bad_sigs, BuildOptions{});
        FAIL("expected BuildError");
    } catch (const BuildError& e) {
        CHECK(!e.raw_log().empty());
        CHECK(std::string(e.what()).find("undeclared_identifier_xyz") != std::string::npos);
    }
}
