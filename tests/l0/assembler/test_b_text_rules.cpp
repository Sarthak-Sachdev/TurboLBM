#include <doctest/doctest.h>

#include <string>

#include "../../common/text_rules.hpp"
#include "fixture_b.hpp"

using namespace turbolbm_test_b;

TEST_CASE("no 3-component vector parameter in a generated function") {
    std::string largest;
    for (const bool with_output : {false, true}) {
        World w(with_output ? a1_modules_b() : a1_modules());
        if (with_output) enable_output(w, {"rho", "u"});
        const std::string text = run_real(w).text;
        if (text.size() > largest.size()) largest = text;
    }
    const auto rep = turbolbm::test::scan_vector3_parameters(largest);
    CHECK(rep.heads > 3u);
    for (const auto& h : rep.offenders) MESSAGE("3-component vector parameter: " << h);
    CHECK(rep.offenders.empty());
}

TEST_CASE("the text rule finds a 3-component vector parameter in a helper and ignores kernels and calls") {
    const std::string text =
        "static inline void h(const uint3 xyz, float x) {\n}\n"
        "static inline float g(const float u[3], const uint4 c);\n"
        "KERNEL void k(GLOBAL float* restrict a, const float3 v) {\n"
        "    const float3 w = (float3)(1.0f, 2.0f, 3.0f);\n"
        "    h(c, x);\n"
        "    if (x) { h(c, y); }\n"
        "}\n"
        "static inline void m(const GLOBAL float* restrict p,\n"
        "                     const ulong3 q) {\n}\n";
    const auto rep = turbolbm::test::scan_vector3_parameters(text);
    CHECK(rep.heads == 3u);
    REQUIRE(rep.offenders.size() == 2u);
    CHECK(contains(rep.offenders[0], "static inline void h("));
    CHECK(contains(rep.offenders[1], "ulong3 q"));
}
