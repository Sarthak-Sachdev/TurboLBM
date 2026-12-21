#include "fixture_m12a.hpp"

#include <cmath>
#include <limits>
#include <vector>

#include "sim/scheduler/params.hpp"

using namespace turbolbm_test_m12a;

namespace {

sm::ParamTable table(std::vector<std::uint64_t> times, std::vector<std::vector<double>> values) {
    sm::ParamTable t;
    for (const std::uint64_t x : times) t.times.push_back(static_cast<double>(x));
    t.values = std::move(values);
    return t;
}

const md::ParamDecl& decl(const md::ModuleRegistry& reg, const char* module, const char* param) {
    const md::Module* m = reg.find(module);
    REQUIRE(m != nullptr);
    for (const md::ParamDecl& p : m->params)
        if (p.name == param) return p;
    FAIL("no parameter " << param << " in " << module);
    return m->params.front();
}

template <class F>
std::string error_message(F&& f, turbolbm::ErrorKind kind) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        CHECK((e.kind() == kind));
        return e.what();
    } catch (...) {
        FAIL("threw something other than turbolbm::Error");
    }
    FAIL("expected a turbolbm::Error, none thrown");
    return {};
}

md::ParamDecl scalar_decl(const char* name, md::ParamType type = md::ParamType::f32) {
    md::ParamDecl d;
    d.name = name;
    d.type = type;
    d.len = 1;
    return d;
}

}

TEST_CASE("table: value at time t, linear between points, constant outside, in double") {
    SUBCASE("two points") {
        const sm::ParamTable t = table({0, 10}, {{0.0}, {1.0}});
        CHECK(sm::evaluate(t, 0) == std::vector<double>{0.0});
        CHECK(sm::evaluate(t, 5) == std::vector<double>{0.5});
        CHECK(sm::evaluate(t, 10) == std::vector<double>{1.0});
        CHECK(sm::evaluate(t, 20) == std::vector<double>{1.0});
        CHECK(sm::evaluate(t, 1'000'000'000'000ull) == std::vector<double>{1.0});
    }
    SUBCASE("one point is a constant") {
        const sm::ParamTable t = table({7}, {{0.25}});
        for (const std::uint64_t at : {0ull, 6ull, 7ull, 8ull, 1000ull}) {
            CAPTURE(at);
            CHECK(sm::evaluate(t, at) == std::vector<double>{0.25});
        }
    }
    SUBCASE("constant before the first point") {
        const sm::ParamTable t = table({5, 15}, {{2.0}, {4.0}});
        CHECK(sm::evaluate(t, 0) == std::vector<double>{2.0});
        CHECK(sm::evaluate(t, 4) == std::vector<double>{2.0});
        CHECK(sm::evaluate(t, 5) == std::vector<double>{2.0});
        CHECK(sm::evaluate(t, 10) == std::vector<double>{3.0});
        CHECK(sm::evaluate(t, 15) == std::vector<double>{4.0});
    }
    SUBCASE("several segments, a point is hit exactly") {
        const sm::ParamTable t = table({0, 10, 30}, {{0.0}, {10.0}, {0.0}});
        CHECK(sm::evaluate(t, 10) == std::vector<double>{10.0});
        CHECK(sm::evaluate(t, 20) == std::vector<double>{5.0});
        CHECK(sm::evaluate(t, 25) == std::vector<double>{2.5});
        CHECK(sm::evaluate(t, 30) == std::vector<double>{0.0});
    }
    SUBCASE("per component, one value per time") {
        const sm::ParamTable t = table({0, 10}, {{0.0, 1.0, -2.0}, {1e-4, 3.0, 2.0}});
        const std::vector<double> v = sm::evaluate(t, 5);
        REQUIRE(v.size() == 3);
        CHECK(v[0] == doctest::Approx(0.5e-4).epsilon(1e-15));
        CHECK(v[1] == doctest::Approx(2.0).epsilon(1e-15));
        CHECK(v[2] == doctest::Approx(0.0).epsilon(1e-15));
    }
    SUBCASE("in double: a third of a segment is not rounded to float") {
        const sm::ParamTable t = table({0, 3}, {{0.0}, {1.0}});
        const std::vector<double> v = sm::evaluate(t, 1);
        REQUIRE(v.size() == 1);
        CHECK(v[0] == doctest::Approx(1.0 / 3.0).epsilon(1e-15));
        CHECK(v[0] != static_cast<double>(static_cast<float>(1.0 / 3.0)));
    }
}

TEST_CASE("check_table: Configuration errors naming module and parameter") {
    const md::ModuleRegistry reg = load_modules();
    const md::ParamDecl& omega = decl(reg, "collision.srt", "omega");
    const md::ParamDecl& force = decl(reg, "force.uniform", "body_force");
    REQUIRE(omega.range.has_value());
    REQUIRE(omega.range_open);

    SUBCASE("valid tables pass") {
        CHECK_NOTHROW(sm::check_table(table({0, 10}, {{0.5}, {1.9}}), omega, "collision.srt"));
        CHECK_NOTHROW(sm::check_table(table({3}, {{1.0}}), omega, "collision.srt"));
        CHECK_NOTHROW(sm::check_table(table({0, 10}, {{0.0, 0.0, 0.0}, {1e-4, 0.0, 0.0}}), force, "force.uniform"));
        CHECK_NOTHROW(sm::check_table(table({0, 1, 2}, {{1.0}, {1.0}, {1.0}}), omega, "collision.srt"));
    }
    SUBCASE("decreasing times") {
        const std::string msg = error_message([&] { sm::check_table(table({10, 0}, {{1.0}, {1.2}}), omega, "collision.srt"); }, turbolbm::ErrorKind::Configuration);
        CHECK(contains(msg, "omega"));
        CHECK(contains(msg, "collision.srt"));
    }
    SUBCASE("equal times are not strictly increasing") {
        (void)error_message([&] { sm::check_table(table({4, 4}, {{1.0}, {1.2}}), omega, "collision.srt"); }, turbolbm::ErrorKind::Configuration);
    }
    SUBCASE("a wrong component count") {
        const std::string msg = error_message([&] { sm::check_table(table({0, 10}, {{1.0}, {1.0, 1.0}}), omega, "collision.srt"); }, turbolbm::ErrorKind::Configuration);
        CHECK(contains(msg, "omega"));
        (void)error_message([&] { sm::check_table(table({0, 10}, {{0.0}, {1e-4}}), force, "force.uniform"); }, turbolbm::ErrorKind::Configuration);
        (void)error_message([&] { sm::check_table(table({0, 10}, {{0.0, 0.0, 0.0}, {1e-4, 0.0}}), force, "force.uniform"); }, turbolbm::ErrorKind::Configuration);
    }
    SUBCASE("a value on the open bound 2.0 of collision.srt: the message names module and parameter") {
        const std::string msg = error_message([&] { sm::check_table(table({0, 10}, {{1.0}, {2.0}}), omega, "collision.srt"); }, turbolbm::ErrorKind::Configuration);
        CHECK(contains(msg, "omega"));
        CHECK(contains(msg, "collision.srt"));
    }
    SUBCASE("the other bound, a value outside the range, the first and the last point") {
        for (const double bad : {0.0, -0.5, 2.5}) {
            CAPTURE(bad);
            const std::string a = error_message([&] { sm::check_table(table({0, 10}, {{bad}, {1.0}}), omega, "collision.srt"); }, turbolbm::ErrorKind::Configuration);
            CHECK(contains(a, "omega"));
            (void)error_message([&] { sm::check_table(table({0, 10}, {{1.0}, {bad}}), omega, "collision.srt"); }, turbolbm::ErrorKind::Configuration);
        }
        (void)error_message([&] { sm::check_table(table({0, 10, 20}, {{1.0}, {2.0}, {1.0}}), omega, "collision.srt"); }, turbolbm::ErrorKind::Configuration);
    }
    SUBCASE("a value that is not finite") {
        for (const double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
            CAPTURE(bad);
            (void)error_message([&] { sm::check_table(table({0, 10}, {{1.0}, {bad}}), omega, "collision.srt"); }, turbolbm::ErrorKind::Configuration);
            (void)error_message([&] { sm::check_table(table({0, 10}, {{bad, 0.0, 0.0}, {0.0, 0.0, 0.0}}), force, "force.uniform"); }, turbolbm::ErrorKind::Configuration);
        }
    }
    SUBCASE("any table for an i32 parameter, a single point included") {
        const md::ParamDecl n = scalar_decl("steps_between", md::ParamType::i32);
        const std::string msg = error_message([&] { sm::check_table(table({0, 10}, {{1.0}, {2.0}}), n, "some.module"); }, turbolbm::ErrorKind::Configuration);
        CHECK(contains(msg, "steps_between"));
        CHECK(contains(msg, "some.module"));
        (void)error_message([&] { sm::check_table(table({0}, {{1.0}}), n, "some.module"); }, turbolbm::ErrorKind::Configuration);
    }
    SUBCASE("ASSUMPTION: an empty table and times and values of different lengths are Configuration errors") {
        (void)error_message([&] { sm::check_table(table({}, {}), omega, "collision.srt"); }, turbolbm::ErrorKind::Configuration);
        (void)error_message([&] { sm::check_table(table({0, 10}, {{1.0}}), omega, "collision.srt"); }, turbolbm::ErrorKind::Configuration);
    }
    SUBCASE("a parameter without a range accepts any finite value") {
        const md::ParamDecl free = scalar_decl("free");
        CHECK_NOTHROW(sm::check_table(table({0, 10}, {{-1e30}, {1e30}}), free, "some.module"));
    }
}

TEST_CASE("run-time values are checked like configured ones: i32 integral and in range, f32 not overflowing") {
    const md::ParamDecl n = scalar_decl("steps_between", md::ParamType::i32);
    const md::ParamDecl x = scalar_decl("gain");
    const auto refused = [&](const std::vector<double>& v, const md::ParamDecl& d) {
        const std::string msg = error_message([&] { sm::check_constant(v, d, "some.module"); }, turbolbm::ErrorKind::Configuration);
        CHECK(contains(msg, d.name));
    };
    SUBCASE("i32: 2.5, 1e10, -1e10 are refused naming the parameter; 5, -3 and 0 pass") {
        refused({2.5}, n);
        refused({1e10}, n);
        refused({-1e10}, n);
        CHECK_NOTHROW(sm::check_constant({5.0}, n, "some.module"));
        CHECK_NOTHROW(sm::check_constant({-3.0}, n, "some.module"));
        CHECK_NOTHROW(sm::check_constant({0.0}, n, "some.module"));
    }
    SUBCASE("f32: 1e39 and -1e39 overflow float and are refused; 1e38 passes") {
        refused({1e39}, x);
        refused({-1e39}, x);
        CHECK_NOTHROW(sm::check_constant({1e38}, x, "some.module"));
    }
    SUBCASE("a table with a point that overflows float") {
        const std::string msg = error_message([&] { sm::check_table(table({0, 10}, {{1.0}, {1e39}}), x, "some.module"); }, turbolbm::ErrorKind::Configuration);
        CHECK(contains(msg, "gain"));
        (void)error_message([&] { sm::check_table(table({0, 10}, {{-1e39}, {1.0}}), x, "some.module"); }, turbolbm::ErrorKind::Configuration);
    }
}
