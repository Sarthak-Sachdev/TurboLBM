#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "m15a_assemble.hpp"

using namespace turbolbm::model;
using turbolbm_m15a::attempt;
using turbolbm_m15a::Outcome;

namespace {

bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

void check_refused(const std::vector<std::string>& ops, const char* param, double v, const char* module) {
    INFO("parameter " << param << " = " << v);
    const Outcome o = attempt(ops, true, {{param, v}});
    REQUIRE_MESSAGE(o.threw, "the value was accepted");
    CHECK(o.assembly_error);
    CHECK((o.code == ErrorCode::E_MANIFEST));
    CHECK(o.requirement == "ARCH-16");
    CHECK(o.module == module);
    CHECK(contains(o.what, param));
}

void check_accepted(const std::vector<std::string>& ops, const char* param, double v) {
    INFO("parameter " << param << " = " << v);
    const Outcome o = attempt(ops, true, {{param, v}});
    CHECK_MESSAGE(!o.threw, o.what);
}

}

TEST_CASE("refusals: the baseline configurations assemble") {
    CHECK_FALSE(attempt({"collision.trt"}, true).threw);
    CHECK_FALSE(attempt({"collision.trt", "subgrid.smagorinsky"}, false).threw);
    CHECK_FALSE(attempt({"collision.srt", "subgrid.smagorinsky"}, true).threw);
    CHECK_FALSE(attempt({"collision.trt", "subgrid.smagorinsky", "subgrid.nu_t"}, true).threw);
}

TEST_CASE("refusals: two collision operators (one collide provider)") {
    for (const bool force : {true, false}) {
        const Outcome o = attempt({"collision.srt", "collision.trt"}, force);
        REQUIRE_MESSAGE(o.threw, "SRT with TRT assembled");
        CHECK(o.assembly_error);
        CHECK((o.code == ErrorCode::E_CONFLICT || o.code == ErrorCode::E_PROVIDER_COUNT));
    }
}

TEST_CASE("refusals: omega outside the open range (0, 2) (nu <= 0 and tau- = 1/2 are refused)") {
    for (const char* module : {"collision.trt"}) {
        const std::vector<std::string> ops = {module, "subgrid.smagorinsky"};
        for (const double v : {0.0, 2.0, -0.5, 2.5}) check_refused(ops, "omega", v, module);
        for (const double v : {0.001, 1.0, 1.999}) check_accepted(ops, "omega", v);
    }
    for (const double v : {0.0, 2.0}) check_refused({"collision.srt"}, "omega", v, "collision.srt");
}

TEST_CASE("refusals: trt_lambda outside the open range (0, 100)") {
    for (const double v : {0.0, -0.1, 100.0, 150.0}) check_refused({"collision.trt"}, "trt_lambda", v, "collision.trt");
    for (const double v : {0.0833, 0.1875, 0.25, 99.0}) check_accepted({"collision.trt"}, "trt_lambda", v);
}

TEST_CASE("refusals: les_cs outside [0, 1] (bounds accepted)") {
    for (const double v : {-0.1, 1.5}) check_refused({"collision.trt", "subgrid.smagorinsky"}, "les_cs", v, "subgrid.smagorinsky");
    for (const double v : {0.0, 0.1, 0.3, 1.0}) check_accepted({"collision.trt", "subgrid.smagorinsky"}, "les_cs", v);
}

TEST_CASE("refusals: subgrid.nu_t without subgrid.smagorinsky, and the subgrid model without a collision operator, are E_REQUIRES") {
    {
        const Outcome o = attempt({"collision.trt", "subgrid.nu_t"}, true);
        REQUIRE_MESSAGE(o.threw, "subgrid.nu_t alone assembled");
        CHECK(o.assembly_error);
        CHECK((o.code == ErrorCode::E_REQUIRES));
    }
    {
        const Outcome o = attempt({"subgrid.smagorinsky"}, true);
        REQUIRE_MESSAGE(o.threw, "subgrid.smagorinsky without a collision operator assembled");
        CHECK(o.assembly_error);
        CHECK((o.code == ErrorCode::E_REQUIRES));
    }
}
