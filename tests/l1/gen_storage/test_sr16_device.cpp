#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gen_storage/f16s_rig.hpp"
#include "l1_device.hpp"

using namespace turbolbm::model;
using namespace turbolbm::testing;
using turbolbm::backend::fresh_cache_dir;
using turbolbm::backend::test_device;

namespace {

struct Format {
    const char* name;
    Elem elem;
    F16sVariant variant;
    int emin, mb;
};

void check_format(turbolbm::backend::Device& dev, const Format& f) {
    INFO(f.name);
    F16sRig sr(dev, f.variant, F16sFault::none, f.elem, true);
    F16sRig rne(dev, f.variant, F16sFault::none, f.elem, false);

    std::vector<std::uint16_t> pats;
    for (std::uint32_t h = 0; h < 65536u; ++h)
        if (!(f.elem == Elem::f16s && (h & 0x7C00u) == 0x7C00u && (h & 0x3FFu) != 0u)) pats.push_back(static_cast<std::uint16_t>(h));
    const std::vector<std::uint32_t> bits = sr.load(pats);
    const std::vector<std::uint16_t> again = sr.store(bits);
    std::size_t changed = 0;
    for (std::size_t i = 0; i < pats.size(); ++i) changed += again[i] != pats[i] ? 1u : 0u;
    CHECK_MESSAGE(changed == 0u, changed << " on-grid patterns changed by the stochastic store");
    const float top = static_cast<float>(2.0 - 0.6 * std::ldexp(1.0, -f.mb));
    std::size_t not_max = 0;
    for (const std::uint32_t b : sr.load(sr.store(std::vector<std::uint32_t>(4096, std::bit_cast<std::uint32_t>(top)))))
        not_max += std::bit_cast<float>(b) != static_cast<float>(2.0 - std::ldexp(1.0, -f.mb)) ? 1u : 0u;
    CHECK_MESSAGE(not_max == 0u, not_max << " of 4096 stores of " << top << " are not the largest finite value");

    const std::size_t n = 1u << 16;
    for (const double v : {1820.3 * std::ldexp(1.0, -16), -1820.3 * std::ldexp(1.0, -16), 1.1 * 0.3, 5.7 * std::ldexp(1.0, f.emin - f.mb)}) {
        const float vf = static_cast<float>(v);
        int e2 = 0;
        (void)std::frexp(std::fabs(static_cast<double>(vf)), &e2);
        const int e = std::max(e2 - 1, f.emin);
        const double q = std::ldexp(1.0, e - f.mb);
        const double lo = std::floor(std::fabs(static_cast<double>(vf)) / q) * q;
        const double r = (std::fabs(static_cast<double>(vf)) - lo) / q;
        INFO("v = " << v << ", r = " << r);
        const std::vector<std::uint32_t> in(n, std::bit_cast<std::uint32_t>(vf));
        const std::vector<std::uint32_t> out = sr.load(sr.store(in));
        double sum = 0.0;
        std::size_t outside = 0;
        for (const std::uint32_t b : out) {
            const double d = std::fabs(static_cast<double>(std::bit_cast<float>(b)));
            outside += (d != lo && d != lo + q) ? 1u : 0u;
            sum += d;
        }
        CHECK(outside == 0u);
        const double mean = sum / static_cast<double>(n);
        const double sigma = q * std::sqrt(r * (1.0 - r) / static_cast<double>(n));
        CHECK_MESSAGE(std::fabs(mean - std::fabs(static_cast<double>(vf))) < 5.0 * sigma, "mean " << mean << " sigma " << sigma);
        const double rne_mean = std::fabs(static_cast<double>(std::bit_cast<float>(rne.load(rne.store(std::vector<std::uint32_t>(1, in[0])))[0])));
        CHECK(rne_mean == (r < 0.5 ? lo : lo + q));
    }
}

}

TEST_CASE("stochastic rounding at the 16-bit store: on-grid values unchanged, off-grid values unbiased (f16s software, f16s hardware, f16c)") {
    turbolbm::backend::Device& dev = test_device();
    fresh_cache_dir("sr16");
    const std::vector<StorageBuffer> f32_plain{{"pop_f", Elem::f32, false}}, f32_sr{{"pop_f", Elem::f32, true}};
    CHECK(accessor_section(f32_sr, F16sVariant::hardware) == accessor_section(f32_plain, F16sVariant::hardware));
    check_format(dev, {"f16s software", Elem::f16s, F16sVariant::software, -29, 10});
    if (dev.info().half_storage) check_format(dev, {"f16s hardware", Elem::f16s, F16sVariant::hardware, -29, 10});
    else MESSAGE("device has no half_storage: hardware variant not tested");
    check_format(dev, {"f16c", Elem::f16c, F16sVariant::software, -14, 11});
}
