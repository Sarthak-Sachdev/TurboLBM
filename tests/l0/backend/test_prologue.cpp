#include <doctest/doctest.h>

#include <string>
#include <string_view>

#include "backend/probe.hpp"

namespace {
bool has(std::string_view s, std::string_view what) { return s.find(what) != std::string_view::npos; }
}

TEST_CASE("prologue: contraction off and no vendor keywords") {
    const std::string_view p = turbolbm::backend::portability_prologue();
    REQUIRE(!p.empty());

    CHECK(has(p, "#pragma OPENCL FP_CONTRACT OFF"));
    CHECK_FALSE(has(p, "FP_CONTRACT ON"));
    CHECK_FALSE(has(p, "FP_CONTRACT DEFAULT"));
    CHECK(p.find("#pragma OPENCL FP_CONTRACT OFF") < p.find("FMA"));

    CHECK(has(p, "#define KERNEL"));
    CHECK(has(p, "#define GLOBAL"));
    CHECK(has(p, "#define CONSTANT"));
    CHECK(has(p, "#define FMA"));
    CHECK(has(p, "fma("));
    CHECK_FALSE(has(p, "mad("));

    for (std::string_view bad : {"#pragma OPENCL EXTENSION", "cl_khr", "cl_amd", "cl_intel", "cl_nv", "__attribute__",
                                 "native_", "__builtin", "cl_arm"})
        CHECK_FALSE(has(p, bad));

    CHECK_FALSE(has(p, "index_t"));
    CHECK_FALSE(has(p, "celltype_t"));

    const std::string_view m = turbolbm::backend::portability_prologue(false);
    CHECK(has(m, "#pragma OPENCL FP_CONTRACT ON"));
    CHECK_FALSE(has(m, "FP_CONTRACT OFF"));
    CHECK(has(m, "#define FMA"));
}
