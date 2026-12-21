#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend.hpp"
#include "backend/cache.hpp"
#include "backend/probe.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::backend;

namespace {

const CompilerProbe& store_address() {
    for (const CompilerProbe& p : compiler_probes())
        if (p.name == "store_address") return p;
    FAIL("compiler_probes() has no probe named store_address");
    return compiler_probes().front();
}

using turbolbm::test::count_of;

}

TEST_CASE("probe reference") {
    REQUIRE(compiler_probes().size() >= 1);
    const CompilerProbe& p = store_address();
    CHECK(p.elements == 315);
    CHECK(p.global == 64);
    CHECK(p.local == 64);

    const std::vector<float> ref = probe_reference(p);
    REQUIRE(ref.size() == 315);
    for (unsigned k = 0; k < 9; ++k)
        for (unsigned n = 0; n < 35; ++n) CHECK(ref[k * 35 + n] == static_cast<float>(k * 35 + n + 1));
    CHECK(probe_result_ok(p, ref));

    std::vector<float> defect = ref;
    for (std::size_t i = 0; i < 24; ++i) {
        defect[i] = ref[256 + i];
        defect[256 + i] = -1.0f;
    }
    std::size_t differing = 0;
    for (std::size_t i = 0; i < 315; ++i) differing += (defect[i] != ref[i]) ? 1 : 0;
    CHECK(differing == 48);
    CHECK_FALSE(probe_result_ok(p, defect));

    for (std::size_t idx : {std::size_t{0}, std::size_t{157}, std::size_t{314}}) {
        std::vector<float> one = ref;
        one[idx] += 1.0f;
        CHECK_FALSE(probe_result_ok(p, one));
        one[idx] = -1.0f;
        CHECK_FALSE(probe_result_ok(p, one));
    }
}

TEST_CASE("no workaround option") {
    DeviceInfo info;
    info.name = "Device X";
    info.driver = "1.2.3";
    info.platform = "P";
    const BuildOptions det;
    BuildOptions soft;
    soft.f16s_variant = "software";
    BuildOptions meas;
    meas.deterministic = false;
    for (bool cr : {false, true}) {
        info.cr_div_sqrt = cr;
        for (const BuildOptions& bo : {BuildOptions{}, det, soft, meas})
            CHECK(build_option_string(info, bo).find("-cl-opt-disable") == std::string::npos);
    }
}

TEST_CASE("probe source") {
    const CompilerProbe& p = store_address();
    const std::string_view src = p.source;
    CHECK_FALSE(src.empty());
    CHECK(count_of(src, "kernel") == 1);
    CHECK(src.find("void t(") != std::string_view::npos);
    CHECK(src.find("#pragma") == std::string_view::npos);
    CHECK(src.find("(ulong)k * 35u + n") != std::string_view::npos);
}
