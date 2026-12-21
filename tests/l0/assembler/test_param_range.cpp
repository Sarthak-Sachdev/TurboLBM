#include <doctest/doctest.h>

#include "fixture_b.hpp"

using namespace turbolbm_test_b;

namespace {

Module range_module(bool open) {
    Module m = make_module("range.test");
    ParamDecl p;
    p.name = "gamma";
    p.type = ParamType::f32;
    p.len = 1;
    p.def = {1.0};
    p.range = std::array<double, 2>{0.0, 2.0};
    p.range_open = open;
    m.params.push_back(p);
    FragSpec s;
    s.stage = Stage::incoming;
    s.set = "f";
    s.file = "range.clh";
    s.text = "f.rho_w = P.gamma;\n";
    s.reads = {"P.gamma"};
    s.writes = {"f.rho_w"};
    add_fragment(m, s);
    return m;
}

bool refused(bool open, double v, bool fold, AssemblyError* out = nullptr) {
    World w;
    w.add_enabled(range_module(open));
    w.cfg.params["gamma"] = ParamValue{{v}, fold};
    try {
        static_cast<void>(run_real(w));
    } catch (const AssemblyError& e) {
        if (out != nullptr) *out = e;
        return true;
    }
    return false;
}

}

TEST_CASE("configured value against an open range (0, 2): bounds and outside refused, inside accepted") {
    for (const bool fold : {false, true}) {
        for (const double v : {0.0, 2.0, 2.5, -0.1}) {
            INFO("open range, fold " << fold << ", value " << v);
            AssemblyError e(ErrorCode::E_MISSING_VALUE, "", "", {}, "");
            if (!refused(true, v, fold, &e)) {
                CHECK_MESSAGE(false, "the value was accepted");
                continue;
            }
            CHECK((e.code() == ErrorCode::E_MANIFEST));
            CHECK(e.requirement() == "ARCH-16");
            CHECK(e.module() == "range.test");
            CHECK(contains(e.what(), "gamma"));
            CHECK(contains(e.what(), "range.test"));
        }
        for (const double v : {1.999, 0.001}) {
            INFO("open range, fold " << fold << ", value " << v);
            CHECK_FALSE(refused(true, v, fold));
        }
    }
}

TEST_CASE("configured value against a closed range [0, 2]: bounds accepted, outside refused") {
    for (const bool fold : {false, true}) {
        for (const double v : {0.0, 2.0, 1.0}) {
            INFO("closed range, fold " << fold << ", value " << v);
            CHECK_FALSE(refused(false, v, fold));
        }
        for (const double v : {2.5, -0.1}) {
            INFO("closed range, fold " << fold << ", value " << v);
            AssemblyError e(ErrorCode::E_MISSING_VALUE, "", "", {}, "");
            if (!refused(false, v, fold, &e)) {
                CHECK_MESSAGE(false, "the value was accepted");
                continue;
            }
            CHECK((e.code() == ErrorCode::E_MANIFEST));
            CHECK(e.requirement() == "ARCH-16");
            CHECK(e.module() == "range.test");
            CHECK(contains(e.what(), "gamma"));
        }
    }
}
