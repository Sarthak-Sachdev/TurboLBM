#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "l3_rig.hpp"

using namespace turbolbm_l3;

namespace {

struct SpecValue {
    const char* key;
    double threshold;
};

const std::vector<SpecValue>& spec_values() {
    static const std::vector<SpecValue> v = {
        {"C1/f32", 6.8e-5},          {"C2/local/f32", 8.0e-5},      {"C2/reference", 5.0e-2},        {"P2/trt/f32", 0.29e-2},          {"P2/srt/f32", 0.62e-2},         {"P2/mrt_unity/f32", 0.0053e-2},
        {"P2/mrt_trt/f32", 0.0053e-2}, {"P3/d3q19/trt/f32", 0.25e-2}, {"P3/d3q19/srt/f32", 0.24e-2},   {"P3/d3q19/mrt_trt/f32", 0.24e-2}, {"P3/d3q15/srt/f32", 0.45e-2},   {"P3/d3q15/trt/f32", 0.45e-2},
        {"P3/d3q15/mrt_trt/f32", 0.45e-2}, {"P3/d3q27/srt/f32", 0.38e-2}, {"P3/d3q27/trt/f32", 0.38e-2}, {"SW1/nu", 0.18e-2},              {"SW1/nu_bulk", 1.2e-2},         {"TG/srt", 1.6e-3},
        {"TG/trt_mrt", 1.2e-3},      {"S1", 2.1e-2},                {"S2", 1.4e-2},                  {"S3", 1.0e-2}};
    return v;
}
const std::vector<const char*>& designer_keys() {
    static const std::vector<const char*> v = {"smoke/P3R15", "smoke/S4L64", "smoke/S3L64"};
    return v;
}

bool near(double a, double b, double rel = 1e-12) { return std::fabs(a - b) <= rel * std::fabs(b); }

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}

TEST_CASE("frozen thresholds file: every key, the documented values, the rule threshold = ceil2(factor x reference)") {
    std::vector<std::string> keys;
    for (const SpecValue& s : spec_values()) keys.push_back(s.key);
    for (const char* k : designer_keys()) keys.push_back(k);
    keys.push_back("P2/trt_analytic/f32");
    CHECK(keys.size() == 26);

    bool any_device = false;
    for (const std::string& k : keys) {
        INFO("key " << k);
        const Frozen f = frozen(k);
        CHECK(f.threshold > 0.0);
        CHECK((f.source == "spec" || f.source == "designer" || f.source == "device"));
        CHECK((f.kind == "discretisation" || f.kind == "round-off" || f.kind == "band" || f.kind == "shape" || f.kind == "design"));
        if (f.kind == "band" || f.kind == "design" || f.kind == "shape") CHECK(f.factor == 1.0);
        else CHECK((f.factor == 1.5 || f.factor == 10.0));
        if (!f.variant.empty()) CHECK((f.variant == "two_array" || f.variant == "inplace"));
        if (f.variant == "inplace") CHECK(!f.reason.empty());
        else CHECK(f.reason.empty());
        if (f.source == "device") CHECK(!provenance_of(k).device.empty());
        if (f.source == "device") any_device = true;
        if (k == "S1" || k == "S2" || k == "S3") CHECK(f.variant == "inplace");
        if (f.kind == "band") {
            REQUIRE(f.low.has_value());
            CHECK(*f.low > 0.0);
            CHECK(*f.low < f.threshold);
        }
        if ((f.kind == "discretisation" || f.kind == "round-off") && f.reference_spec && f.source != "device") CHECK(near(f.threshold, ceil2(f.factor * *f.reference_spec), 1e-9));
        if (f.kind == "discretisation" || f.kind == "round-off") CHECK(f.reference_spec.has_value());
    }
    CHECK(provenance_of("S1").variant == "inplace");
    CHECK(provenance_of("P2/trt/f32").variant == frozen_provenance().variant);
    for (const SpecValue& s : spec_values()) {
        INFO("spec key " << s.key);
        const Frozen f = frozen(s.key);
        if (f.source == "spec") CHECK(near(f.threshold, s.threshold, 1e-9));
        else CHECK(f.source == "device");
    }
    for (const char* k : designer_keys()) CHECK(frozen(k).source != "spec");

    const Provenance p = frozen_provenance();
    if (any_device) {
        CHECK(!p.device.empty());
        CHECK(!p.driver.empty());
        CHECK(!p.platform.empty());
        CHECK(!p.date.empty());
        CHECK(!p.commit.empty());
        CHECK(!p.preset.empty());
        CHECK((p.variant == "two_array"));
    }
}

TEST_CASE("ceil2 rounds up to two significant digits") {
    CHECK(near(ceil2(0.042891), 0.043, 1e-12));
    CHECK(near(ceil2(1.5 * 6.797e-6), 1.1e-5, 1e-12));
    CHECK(near(ceil2(2.1), 2.1, 1e-12));
    CHECK(near(ceil2(0.0135), 0.014, 1e-12));
    CHECK(near(ceil2(1.5 * 0.0035e-2), 0.0053e-2, 1e-12));
    CHECK(near(ceil2(99.5), 100.0, 1e-12));
    CHECK(near(ceil2(1e-5), 1e-5, 1e-12));
    CHECK(ceil2(0.0431) > 0.043);
}

TEST_CASE("a key a test needs that is missing fails with the key: a copy of the file without one key") {
    toml::table full = parse_frozen_text(read_text(frozen_path()));
    REQUIRE(full.contains("P2/srt/f32"));
    full.erase("P2/srt/f32");
    std::ostringstream printed;
    printed << full;
    const toml::table without = parse_frozen_text(printed.str());
    const std::string text = read_text(frozen_path());
    CHECK_NOTHROW(frozen_from(without, "P2/trt/f32"));
    bool threw = false;
    try {
        (void)frozen_from(without, "P2/srt/f32");
    } catch (const turbolbm::Error& e) {
        threw = true;
        CHECK(std::string(e.what()).find("P2/srt/f32") != std::string::npos);
    }
    CHECK(threw);
    CHECK_THROWS_AS(frozen_from(parse_frozen_text(text), "no/such/key"), turbolbm::Error);
    CHECK_THROWS_AS(parse_frozen_text("[unterminated"), turbolbm::Error);
}

TEST_CASE("geometry counts of the Stokes cases (host only)") {
    constexpr std::size_t L = 256;
    const turbolbm_geom::Box box{256, 256, 256};
    {
        const std::vector<std::uint8_t> m = turbolbm_geom::box_faces(box);
        std::size_t n = 0;
        for (const std::uint8_t v : m) n += v;
        CHECK(n == 6 * L * L - 12 * L + 8);
        CHECK(n == 390152);
    }
    const auto octant_count = [](std::int64_t R) {
        std::int64_t n = 0;
        for (std::int64_t p = 1; p <= 2 * R; p += 2)
            for (std::int64_t q = 1; q <= 2 * R; q += 2)
                for (std::int64_t s = 1; s <= 2 * R; s += 2)
                    if (p * p + q * q + s * s <= 4 * R * R) ++n;
        return static_cast<std::size_t>(8 * n);
    };
    for (const std::uint32_t R : {8u, 16u}) {
        const std::vector<std::uint8_t> m = turbolbm_geom::sphere(256, R);
        std::size_t n = 0;
        for (const std::uint8_t v : m) n += v;
        INFO("R " << R);
        CHECK(n == octant_count(R));
        CHECK(n == (R == 8 ? 2176u : 17256u));
    }
    {
        std::size_t n = 0;
        const auto inner = [&](std::uint32_t i) { return i >= 1 && i <= L - 2; };
        const auto layer = [&](std::uint32_t i) { return i == 1 || i == L - 2; };
        for (std::uint32_t z = 0; z < L; ++z)
            for (std::uint32_t y = 0; y < L; ++y)
                for (std::uint32_t x = 0; x < L; ++x)
                    if (inner(x) && inner(y) && inner(z) && (layer(x) || layer(y) || layer(z))) ++n;
        CHECK(n == (L - 2) * (L - 2) * (L - 2) - (L - 4) * (L - 4) * (L - 4));
        CHECK(n == 6 * 254 * 254 - 12 * 254 + 8);
        CHECK(n == 384056);
    }
}
