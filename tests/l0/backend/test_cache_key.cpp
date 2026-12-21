#include <doctest/doctest.h>

#include <cctype>
#include <filesystem>
#include <set>
#include <string>

#include "backend/cache.hpp"

using namespace turbolbm::backend;

namespace {

CacheKeyInput base_input() {
    CacheKeyInput in;
    in.device = "Device X";
    in.driver = "1.2.3";
    in.platform = "OpenCL 3.0 Platform";
    in.options = "-cl-std=CL1.2";
    in.f16s_variant = "hardware";
    in.source = "kernel void k() {}\n";
    return in;
}

bool is_lower_hex32(const std::string& s) {
    if (s.size() != 32) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

DeviceInfo info_with(bool cr) {
    DeviceInfo d;
    d.name = "Device X";
    d.driver = "1.2.3";
    d.platform = "P";
    d.cr_div_sqrt = cr;
    return d;
}

}

TEST_CASE("cache key: every field changes the key") {
    const CacheKeyInput base = base_input();
    const std::string k0 = cache_key(base);
    CHECK(is_lower_hex32(k0));
    CHECK(cache_key(base_input()) == k0);

    std::set<std::string> keys{k0};
    auto vary = [&](auto member) {
        CacheKeyInput in = base;
        in.*member += "x";
        const std::string k = cache_key(in);
        CHECK(is_lower_hex32(k));
        CHECK(k != k0);
        keys.insert(k);
    };
    vary(&CacheKeyInput::device);
    vary(&CacheKeyInput::driver);
    vary(&CacheKeyInput::platform);
    vary(&CacheKeyInput::options);
    vary(&CacheKeyInput::f16s_variant);
    vary(&CacheKeyInput::source);
    CHECK(keys.size() == 7);
}

TEST_CASE("cache key: field boundaries are part of the key") {
    const CacheKeyInput base = base_input();
    using M = std::string CacheKeyInput::*;
    const M order[] = {&CacheKeyInput::device,  &CacheKeyInput::driver,       &CacheKeyInput::platform,
                       &CacheKeyInput::options, &CacheKeyInput::f16s_variant, &CacheKeyInput::source};
    for (int i = 0; i + 1 < 6; ++i) {
        CacheKeyInput moved = base;
        std::string& a = moved.*order[i];
        std::string& b = moved.*order[i + 1];
        REQUIRE(!a.empty());
        b.insert(b.begin(), a.back());
        a.pop_back();
        CHECK(cache_key(moved) != cache_key(base));
    }
    CacheKeyInput x = base_input(), y = base_input();
    x.device = "ab"; x.driver = "c";
    y.device = "a";  y.driver = "bc";
    CHECK(cache_key(x) != cache_key(y));
}

TEST_CASE("cache dir: set and get") {
    const std::filesystem::path before = cache_dir();
    CHECK(!before.empty());
    const std::filesystem::path p = std::filesystem::temp_directory_path() / "turbolbm-l0-cache-dir-test";
    set_cache_dir(p);
    CHECK(cache_dir() == p);
    set_cache_dir(before);
    CHECK(cache_dir() == before);
}

TEST_CASE("options: deterministic string") {
    BuildOptions det;
    CHECK(det.deterministic);
    CHECK(det.f16s_variant == "hardware");

    CHECK(build_option_string(info_with(false), det) == "-cl-std=CL1.2");
    CHECK(build_option_string(info_with(true), det) == "-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt");

    BuildOptions soft;
    soft.f16s_variant = "software";
    CHECK(build_option_string(info_with(false), soft) == "-cl-std=CL1.2");

    for (bool cr : {false, true}) {
        const std::string s = build_option_string(info_with(cr), det);
        for (const char* forbidden : {"-cl-fast-relaxed-math", "-cl-mad-enable", "-cl-unsafe-math-optimizations",
                                      "-cl-finite-math-only", "-cl-no-signed-zeros"})
            CHECK(s.find(forbidden) == std::string::npos);
    }
}

TEST_CASE("options: measurement build") {
    BuildOptions meas;
    meas.deterministic = false;
    for (bool cr : {false, true}) {
        const std::string s = build_option_string(info_with(cr), meas);
        CHECK(s.find("-cl-std=CL1.2") != std::string::npos);
        CHECK(s.find("-cl-mad-enable") != std::string::npos);
        CHECK(s.find("-cl-fast-relaxed-math") != std::string::npos);
        CHECK(s != build_option_string(info_with(cr), BuildOptions{}));
    }
}
