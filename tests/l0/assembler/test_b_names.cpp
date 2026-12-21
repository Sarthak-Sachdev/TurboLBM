#include <doctest/doctest.h>

#include <cmath>
#include <limits>

#include "fixture_b.hpp"

using namespace turbolbm_test_b;

namespace {

Module reader_module(const std::string& name, std::vector<std::string> reads, const std::string& text) {
    return one_fragment_module(name, Stage::incoming, "f", "reader.clh", text, std::move(reads), {"f.rho_w"});
}

}

TEST_CASE("unknown name: a configured parameter nothing declares") {
    World w;
    w.cfg.params["omegaa"] = ParamValue{{1.0}, false};
    const auto e = expect_assembly_error([&] { run_real(w); });
    CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
    CHECK(e.module().empty());
    CHECK(contains(e.what(), "omegaa"));
}

TEST_CASE("unknown name: a folded parameter nothing declares") {
    World w;
    w.cfg.params["omegaa"] = ParamValue{{1.0}, true};
    const auto e = expect_assembly_error([&] { run_real(w); });
    CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
}

TEST_CASE("unknown name: a read of P.missing") {
    World w;
    w.add_enabled(reader_module("bad.param", {"P.missing"}, "f.rho_w = P.missing;\n"));
    const auto e = expect_assembly_error([&] { run_real(w); });
    CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
    CHECK(e.module() == "bad.param");
    CHECK(contains(e.what(), "missing"));
}

TEST_CASE("unknown name: a read of a field nothing declares") {
    World w;
    w.add_enabled(reader_module("bad.field", {"nosuch"}, "f.rho_w = FIELD_READ(nosuch, n);\n"));
    const auto e = expect_assembly_error([&] { run_real(w); });
    CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
    CHECK(e.module() == "bad.field");
    CHECK(contains(e.what(), "nosuch"));
}

TEST_CASE("unknown name: a derived output nothing declares") {
    {
        World w;
        w.cfg.derived_outputs = {"pressure"};
        const auto e = expect_assembly_error([&] { run_real(w); });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
        CHECK(contains(e.what(), "pressure"));
    }
    {
        const auto e = expect_assembly_error([&] {
            Modules m = a1_modules_b({"pressure"});
            World w(std::move(m));
            enable_output(w, {"pressure"});
            run_real(w);
        });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
    }
}

TEST_CASE("unknown name: core derived outputs are rho and u only") {
    const auto e = expect_assembly_error([&] {
        Modules m = a1_modules_b({"f"});
        World w(std::move(m));
        enable_output(w, {"f"});
        run_real(w);
    });
    CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
}

TEST_CASE("missing value: no default and no user value") {
    Modules m = a1_modules();
    m.srt.params[0].def.clear();
    {
        World w(std::move(m));
        const auto e = expect_assembly_error([&] { run_real(w); });
        CHECK((e.code() == ErrorCode::E_MISSING_VALUE));
        CHECK(e.module() == "collision.srt");
        CHECK(contains(e.what(), "omega"));
    }
    {
        Modules m2 = a1_modules();
        m2.srt.params[0].def.clear();
        World w(std::move(m2));
        w.cfg.params["omega"] = ParamValue{{}, true};
        const auto e = expect_assembly_error([&] { run_real(w); });
        CHECK((e.code() == ErrorCode::E_MISSING_VALUE));
        CHECK(e.module() == "collision.srt");
    }
}

TEST_CASE("missing value: a user value makes the program valid") {
    for (const bool fold : {false, true}) {
        Modules m = a1_modules();
        m.srt.params[0].def.clear();
        World w(std::move(m));
        w.cfg.params["omega"] = ParamValue{{1.2}, fold};
        CHECK_NOTHROW(run_real(w));
    }
}

TEST_CASE("missing value: a value of the wrong length or not finite") {
    {
        World w;
        w.cfg.params["body_force"] = ParamValue{{0.1, 0.2}, false};
        const auto e = expect_assembly_error([&] { run_real(w); });
        CHECK((e.code() == ErrorCode::E_MISSING_VALUE));
        CHECK(contains(e.what(), "body_force"));
    }
    {
        World w;
        w.cfg.params["omega"] = ParamValue{{std::numeric_limits<double>::quiet_NaN()}, false};
        const auto e = expect_assembly_error([&] { run_real(w); });
        CHECK((e.code() == ErrorCode::E_MANIFEST));
        CHECK(e.module() == "collision.srt");
    }
    {
        World w;
        w.cfg.params["omega"] = ParamValue{{std::numeric_limits<double>::infinity()}, true};
        const auto e = expect_assembly_error([&] { run_real(w); });
        CHECK((e.code() == ErrorCode::E_MANIFEST));
    }
}

TEST_CASE("front end is asked after the structural checks") {
    World w;
    w.cfg.params["omegaa"] = ParamValue{{1.0}, false};
    w.disable("lattice.d3q19");
    const auto e = expect_assembly_error([&] { run_real(w); });
    CHECK((e.code() == ErrorCode::E_REQUIRES));
}
