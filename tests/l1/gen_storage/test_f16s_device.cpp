#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "gen_storage/f16s_rig.hpp"
#include "l1_device.hpp"
#include "model/gen_storage/f16s_soft.hpp"

using namespace turbolbm::model;
using namespace turbolbm::testing;
using turbolbm::backend::fresh_cache_dir;
using turbolbm::backend::test_device;

namespace {

std::string name_of(std::uint32_t input) {
    for (const F16sVector& v : f16s_vectors())
        if (v.input == input) return std::string(v.name);
    return "<no vector " + std::to_string(input) + ">";
}

std::vector<std::string> sorted(std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    return v;
}

bool has_prefix(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

}

TEST_CASE("hardware accessor on the device") {
    turbolbm::backend::Device& dev = test_device();
    if (!dev.info().half_storage) {
        MESSAGE("device has no half_storage: hardware accessor not tested");
        return;
    }
    fresh_cache_dir("f16s_hw");
    F16sRig rig(dev, F16sVariant::hardware);
    const std::vector<std::string> failures = run_f16s_checks(rig);
    CHECK(failures.empty());
    for (const std::string& f : failures) MESSAGE(f);
}

TEST_CASE("software accessor on the device") {
    turbolbm::backend::Device& dev = test_device();
    fresh_cache_dir("f16s_sw");
    F16sRig rig(dev, F16sVariant::software);
    const std::vector<std::string> failures = run_f16s_checks(rig);
    CHECK(failures.empty());
    for (const std::string& f : failures) MESSAGE(f);
}

TEST_CASE("variants give identical bits") {
    turbolbm::backend::Device& dev = test_device();
    fresh_cache_dir("f16s_both");
    const bool hw = dev.info().half_storage;
    if (!hw) MESSAGE("device has no half_storage: software variant against the host codec only");
    F16sRig soft_rig(dev, F16sVariant::software);
    std::unique_ptr<F16sRig> hard_rig;
    if (hw) hard_rig = std::make_unique<F16sRig>(dev, F16sVariant::hardware);

    constexpr std::uint32_t total = 1u << 24, chunk = 1u << 22;
    std::vector<std::uint32_t> in(chunk);
    std::uint64_t bad_sw = 0, bad_hw = 0, first_sw = ~0ull, first_hw = ~0ull;
    for (std::uint32_t base = 0; base < total; base += chunk) {
        for (std::uint32_t j = 0; j < chunk; ++j) {
            const std::uint32_t k = base + j;
            in[j] = (k << 8) | (k & 0xFFu);
        }
        const std::vector<std::uint16_t> sw = soft_rig.store(in);
        std::vector<std::uint16_t> hd;
        if (hw) hd = hard_rig->store(in);
        for (std::uint32_t j = 0; j < chunk; ++j) {
            const std::uint16_t host = f16s_soft_encode(in[j]);
            if (is_nan32(in[j])) {
                if (!(is_nan16(sw[j]) && is_nan16(host))) {
                    if (bad_sw++ == 0) first_sw = in[j];
                }
                if (hw && !is_nan16(hd[j])) {
                    if (bad_hw++ == 0) first_hw = in[j];
                }
            } else {
                if (sw[j] != host) {
                    if (bad_sw++ == 0) first_sw = in[j];
                }
                if (hw && hd[j] != host) {
                    if (bad_hw++ == 0) first_hw = in[j];
                }
            }
        }
    }
    CAPTURE(first_sw);
    CAPTURE(first_hw);
    CHECK(bad_sw == 0);
    CHECK(bad_hw == 0);
}

TEST_CASE("self-test keeps hardware on a conforming device") {
    turbolbm::backend::Device& dev = test_device();
    fresh_cache_dir("f16s_select");
    const F16sSelfTest r = select_f16s_variant(dev);
    if (dev.info().half_storage) {
        CHECK(r.hardware_tried);
        CHECK(r.variant == F16sVariant::hardware);
        CHECK(r.hardware_failures.empty());
        for (const std::string& f : r.hardware_failures) MESSAGE(f);
    } else {
        CHECK_FALSE(r.hardware_tried);
        CHECK(r.variant == F16sVariant::software);
        CHECK(r.hardware_failures.empty());
    }
}

TEST_CASE("fault: truncating store falls back") {
    turbolbm::backend::Device& dev = test_device();
    if (!dev.info().half_storage) {
        MESSAGE("device has no half_storage: the hardware variant is not tried, fault not applicable");
        return;
    }
    fresh_cache_dir("f16s_trunc");
    const F16sSelfTest r = select_f16s_variant(dev, F16sFault::store_truncate);
    CHECK(r.hardware_tried);
    CHECK(r.variant == F16sVariant::software);
    const std::vector<std::string> expected{
        name_of(0xBF333333u) + " (stored)",
        name_of(0x3F803000u) + " (stored)",
        name_of(0x3FFFF000u) + " (stored)",
        name_of(0x40000000u) + " (stored)",
        name_of(0x2C400000u) + " (stored)",
        name_of(0x2EDBE6FFu) + " (stored)",
    };
    CHECK(sorted(r.hardware_failures) == sorted(expected));
}

TEST_CASE("fault: flushing load falls back") {
    turbolbm::backend::Device& dev = test_device();
    if (!dev.info().half_storage) {
        MESSAGE("device has no half_storage: the hardware variant is not tried, fault not applicable");
        return;
    }
    fresh_cache_dir("f16s_flush");
    const F16sSelfTest r = select_f16s_variant(dev, F16sFault::load_flush_subnormal);
    CHECK(r.hardware_tried);
    CHECK(r.variant == F16sVariant::software);
    const std::vector<std::string> expected{
        name_of(0x2C000000u) + " (decoded)",
        name_of(0x2C400000u) + " (decoded)",
        name_of(0x2EDBE6FFu) + " (decoded)",
        "round trip (2046 patterns)",
    };
    CHECK(sorted(r.hardware_failures) == sorted(expected));
    CHECK(std::any_of(r.hardware_failures.begin(), r.hardware_failures.end(),
                      [](const std::string& s) { return has_prefix(s, "round trip ("); }));
}

TEST_CASE("software failure stops the run") {
    turbolbm::backend::Device& dev = test_device();
    fresh_cache_dir("f16s_corrupt");
    bool threw = false;
    try {
        (void)select_f16s_variant(dev, F16sFault::software_corrupt);
    } catch (const turbolbm::Error& e) {
        threw = true;
        CHECK(e.kind() == turbolbm::ErrorKind::Device);
        const std::string msg = e.what();
        CHECK(msg.find("software") != std::string::npos);
        CHECK(msg.find("(stored)") != std::string::npos);
    }
    CHECK(threw);
}

TEST_CASE("f16s: hardware and software encode agree at every rounding boundary") {
    turbolbm::backend::Device& dev = test_device();
    fresh_cache_dir("f16s_boundary");
    const bool hw = dev.info().half_storage;
    if (!hw) MESSAGE("device has no half_storage: software variant against the host codec only");
    F16sRig soft_rig(dev, F16sVariant::software);
    std::unique_ptr<F16sRig> hard_rig;
    if (hw) hard_rig = std::make_unique<F16sRig>(dev, F16sVariant::hardware);

    std::vector<std::uint32_t> in;
    for (std::uint32_t m = 0; m <= 0x7BFFu; ++m) {
        const double lo = std::bit_cast<float>(f16s_soft_decode(static_cast<std::uint16_t>(m)));
        const double hi = m == 0x7BFFu ? 2.0 : std::bit_cast<float>(f16s_soft_decode(static_cast<std::uint16_t>(m + 1)));
        const float mid = static_cast<float>((lo + hi) / 2.0);
        REQUIRE(static_cast<double>(mid) == (lo + hi) / 2.0);
        const std::uint32_t b = std::bit_cast<std::uint32_t>(mid);
        for (std::uint32_t sign : {0u, 0x80000000u})
            for (std::uint32_t d : {b - 1u, b, b + 1u}) in.push_back(sign | d);
    }
    REQUIRE(in.size() == 190464);
    const std::vector<std::uint16_t> sw = soft_rig.store(in);
    std::vector<std::uint16_t> hd;
    if (hw) hd = hard_rig->store(in);
    std::uint64_t bad_sw = 0, bad_hw = 0, first_sw = ~0ull, first_hw = ~0ull;
    for (std::size_t i = 0; i < in.size(); ++i) {
        const std::uint16_t host = f16s_soft_encode(in[i]);
        if (sw[i] != host && bad_sw++ == 0) first_sw = in[i];
        if (hw && hd[i] != host && bad_hw++ == 0) first_hw = in[i];
    }
    CAPTURE(first_sw);
    CAPTURE(first_hw);
    CHECK(bad_sw == 0);
    CHECK(bad_hw == 0);
}

TEST_CASE("f16s: device decode equals the host decode for all 65536 patterns") {
    turbolbm::backend::Device& dev = test_device();
    fresh_cache_dir("f16s_decode");
    std::vector<std::uint16_t> all(65536);
    for (std::uint32_t h = 0; h < 65536u; ++h) all[h] = static_cast<std::uint16_t>(h);
    for (F16sVariant var : {F16sVariant::hardware, F16sVariant::software}) {
        if (var == F16sVariant::hardware && !dev.info().half_storage) {
            MESSAGE("device has no half_storage: hardware decode not tested");
            continue;
        }
        CAPTURE(variant_name(var));
        F16sRig rig(dev, var);
        const std::vector<std::uint32_t> d = rig.load(all);
        std::uint32_t bad = 0, first = 0;
        for (std::uint32_t h = 0; h < 65536u; ++h) {
            const std::uint32_t host = f16s_soft_decode(static_cast<std::uint16_t>(h));
            const bool ok = is_nan16(h) ? is_nan32(d[h]) : d[h] == host;
            if (!ok && bad++ == 0) first = h;
        }
        CAPTURE(first);
        CHECK(bad == 0);
    }
}

TEST_CASE("self-test: a requested software variant skips the hardware attempt") {
    turbolbm::backend::Device& dev = test_device();
    fresh_cache_dir("f16s_requested");
    const F16sSelfTest r = select_f16s_variant(dev, F16sFault::none, F16sVariant::software);
    CHECK_FALSE(r.hardware_tried);
    CHECK(r.variant == F16sVariant::software);
    CHECK(r.hardware_failures.empty());
    CHECK_THROWS_AS((void)select_f16s_variant(dev, F16sFault::software_corrupt, F16sVariant::software), turbolbm::Error);
}

TEST_CASE("self-test: a failing hardware build is recorded and falls back") {
    turbolbm::backend::Device& dev = test_device();
    if (!dev.info().half_storage) {
        MESSAGE("device has no half_storage: the hardware variant is not tried, fault not applicable");
        return;
    }
    fresh_cache_dir("f16s_hwbuild");
    const F16sSelfTest r = select_f16s_variant(dev, F16sFault::hardware_build_error);
    CHECK(r.hardware_tried);
    CHECK(r.variant == F16sVariant::software);
    REQUIRE(r.hardware_failures.size() == 1);
    CHECK(has_prefix(r.hardware_failures[0], "hardware build"));
}
