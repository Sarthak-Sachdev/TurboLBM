#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/error.hpp"

#if __has_include("sim/geometry/expr/expr.hpp")
#include "sim/geometry/expr/expr.hpp"
#else
namespace turbolbm::sim::expr {
struct Program;
struct Compiled {
    std::shared_ptr<const Program> p;
    std::size_t components = 0;
};
Compiled compile(std::string_view text, const std::map<std::string, double>& constants, bool allow_xyz = true);
struct Point {
    double x = 0, y = 0, z = 0, t = 0;
};
void evaluate(const Compiled&, const Point&, std::span<double> out);
void fill(const Compiled&, std::array<std::uint32_t, 3> shape, double t_steps, std::span<float> out,
          std::optional<std::array<double, 3>> si_m_s_factor = {}, unsigned threads = 0);
}
#endif

namespace {

using namespace turbolbm::sim::expr;
using Constants = std::map<std::string, double>;

std::uint64_t bits(double v) { return std::bit_cast<std::uint64_t>(v); }
std::uint32_t bits(float v) { return std::bit_cast<std::uint32_t>(v); }

double ev1(const std::string& text, const Point& pt = {}, const Constants& c = {}) {
    const Compiled cp = compile(text, c);
    REQUIRE_MESSAGE(cp.components == 1, text);
    std::array<double, 1> out{};
    evaluate(cp, pt, out);
    return out[0];
}

std::vector<double> evn(const std::string& text, const Point& pt = {}, const Constants& c = {}) {
    const Compiled cp = compile(text, c);
    std::vector<double> out(cp.components, -12345.0);
    evaluate(cp, pt, out);
    return out;
}

struct Caught {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string message;
};

template <class F>
Caught catch_error(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return {true, e.kind(), e.what()};
    }
    return {};
}

void check_column(const std::string& text, int column, bool allow_xyz = true, const Constants& c = {}) {
    const Caught r = catch_error([&] { (void)compile(text, c, allow_xyz); });
    INFO("expression: [" << text << "] expected column " << column << " message: " << r.message);
    REQUIRE(r.thrown);
    CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
    const std::string prefix = "IO-28: column " + std::to_string(column) + ":";
    CHECK(r.message.compare(0, prefix.size(), prefix) == 0);
}

}

TEST_CASE("precedence") {
    CHECK(ev1("-2**2") == -4.0);
    CHECK(ev1("2**-1") == 0.5);
    CHECK(ev1("2**3**2") == 512.0);
    CHECK(ev1("1-2-3") == -4.0);
    CHECK(ev1("8/4/2") == 1.0);
    CHECK(ev1("1+2*3") == 7.0);
    CHECK(ev1("(1<2)+(2<=2)+(3>4)") == 2.0);
    CHECK(ev1("where(0,1,2)") == 2.0);
    CHECK(ev1(".5e1") == 5.0);
    CHECK(ev1("(2**3)**2") == 64.0);
    CHECK(ev1("-8**2") == -64.0);
    CHECK(ev1("(-8)**2") == 64.0);
    CHECK(ev1("2**-2**2") == 0.0625);
    CHECK(ev1("-2**-2") == -0.25);
    CHECK(ev1("2*3/4*5") == 7.5);
    CHECK(ev1("1+2*3**2") == 19.0);
    CHECK(ev1("2*-3") == -6.0);
    CHECK(ev1("1--1") == 2.0);
    CHECK(ev1("1 - -1") == 2.0);
    CHECK(ev1("+-+2") == -2.0);
    CHECK(ev1("--2") == 2.0);
    CHECK(ev1("+3") == 3.0);
    CHECK(ev1("10-4+3") == 9.0);
    CHECK(ev1("1/4+1/4") == 0.5);
    CHECK(ev1("1+1==2") == 1.0);
    CHECK(ev1("1<2+3") == 1.0);
    CHECK(ev1("2*3>5") == 1.0);
    CHECK(ev1("2<1") == 0.0);
    CHECK(ev1("1<2") == 1.0);
    CHECK(ev1("2<=1") == 0.0);
    CHECK(ev1("2<=2") == 1.0);
    CHECK(ev1("3>=3") == 1.0);
    CHECK(ev1("2>=3") == 0.0);
    CHECK(ev1("3>2") == 1.0);
    CHECK(ev1("2==2") == 1.0);
    CHECK(ev1("2==3") == 0.0);
    CHECK(ev1("2!=2") == 0.0);
    CHECK(ev1("2!=3") == 1.0);
    CHECK(ev1("-1<0") == 1.0);
    CHECK(ev1("where(1,1,2)") == 1.0);
    CHECK(ev1("where(0.5,1,2)") == 1.0);
    CHECK(ev1("where(-3,1,2)") == 1.0);
    CHECK(ev1("where(2-2,1,2)") == 2.0);
    CHECK(ev1("where(1<2,10,20)") == 10.0);
    CHECK(ev1("where(1>2,10,20)") == 20.0);
    CHECK(ev1("where(0,1,where(1,5,6))") == 5.0);
    CHECK(ev1("where(1,5,1/0)") == 5.0);
    CHECK(ev1("where(0,1/0,7)") == 7.0);
    CHECK(std::isinf(ev1("1/0")));
    CHECK(ev1("1e3") == 1000.0);
    CHECK(ev1("1E+2") == 100.0);
    CHECK(ev1("2.5e-1") == 0.25);
    CHECK(ev1("1.") == 1.0);
    CHECK(ev1("1.e2") == 100.0);
    CHECK(ev1("0.5") == 0.5);
    CHECK(ev1("12345") == 12345.0);
    CHECK(ev1(".25") == 0.25);
    CHECK(ev1("1e1") == 10.0);
    CHECK(bits(ev1("0.1")) == bits(0.1));
    CHECK(bits(ev1("3.141592653589793")) == bits(3.141592653589793));
    CHECK(bits(ev1("123456789.123456789")) == bits(123456789.123456789));
    CHECK(bits(ev1("1.7976931348623157e308")) == bits(1.7976931348623157e308));
    CHECK(ev1("  1 +\t2 *\n 3  ") == 7.0);
    CHECK(ev1("2 ** 3 ** 2") == 512.0);
    const Point p{1.5, -2.0, 4.0, 3.0};
    CHECK(ev1("x", p) == 1.5);
    CHECK(ev1("y", p) == -2.0);
    CHECK(ev1("z", p) == 4.0);
    CHECK(ev1("t", p) == 3.0);
    CHECK(ev1("x+y*z-t", p) == 1.5 + (-2.0) * 4.0 - 3.0);
    CHECK(ev1("-x**2", Point{3, 0, 0, 0}) == -9.0);
    CHECK(bits(ev1("pi")) == bits(3.14159265358979323846));
    CHECK(bits(ev1("e")) == bits(2.71828182845904523536));
    CHECK(bits(ev1("2*e")) == bits(2.0 * 2.71828182845904523536));
    CHECK(ev1("Nx+Ny+Nz") == 0.0);
    const Constants c{{"H", 8.0}, {"my_c", 0.25}, {"_u1", 3.0}, {"x1", 5.0}, {"E", 7.0}};
    CHECK(ev1("H", {}, c) == 8.0);
    CHECK(ev1("H*my_c+_u1", {}, c) == 5.0);
    CHECK(ev1("x1*2", {}, c) == 10.0);
    CHECK(ev1("E", {}, c) == 7.0);
    CHECK(bits(ev1("e", {}, c)) == bits(2.71828182845904523536));
    CHECK(compile("1", {}).components == 1);
    CHECK(compile("1, 2", {}).components == 2);
    CHECK(compile("x, y, z", {}).components == 3);
    CHECK(compile("0.05*(1-(y/H)**2), 0, 0", {{"H", 8.0}}).components == 3);
    const std::vector<double> v = evn("1, 2+3, x, t*2", Point{9, 0, 0, 4});
    REQUIRE(v.size() == 4);
    CHECK(v[0] == 1.0);
    CHECK(v[1] == 5.0);
    CHECK(v[2] == 9.0);
    CHECK(v[3] == 8.0);
    const std::vector<double> w = evn("min(1,2), max(3,4)");
    REQUIRE(w.size() == 2);
    CHECK(w[0] == 1.0);
    CHECK(w[1] == 4.0);
    const Compiled par = compile("t*2+H", {{"H", 8.0}}, false);
    CHECK(par.components == 1);
    std::array<double, 1> out{};
    evaluate(par, Point{0, 0, 0, 3.0}, out);
    CHECK(out[0] == 14.0);
}

TEST_CASE("functions") {
    const double a = 0.3;
    const double b = 0.7;
    const Point p{a, b, 0, 0};
    struct One {
        const char* name;
        double (*f)(double);
    };
    const One ones[] = {
        {"sin", [](double v) { return std::sin(v); }},     {"cos", [](double v) { return std::cos(v); }},
        {"tan", [](double v) { return std::tan(v); }},     {"asin", [](double v) { return std::asin(v); }},
        {"acos", [](double v) { return std::acos(v); }},   {"atan", [](double v) { return std::atan(v); }},
        {"sinh", [](double v) { return std::sinh(v); }},   {"cosh", [](double v) { return std::cosh(v); }},
        {"tanh", [](double v) { return std::tanh(v); }},   {"exp", [](double v) { return std::exp(v); }},
        {"log", [](double v) { return std::log(v); }},     {"log10", [](double v) { return std::log10(v); }},
        {"sqrt", [](double v) { return std::sqrt(v); }},   {"abs", [](double v) { return std::fabs(v); }},
        {"floor", [](double v) { return std::floor(v); }}, {"ceil", [](double v) { return std::ceil(v); }},
    };
    CHECK(sizeof(ones) / sizeof(ones[0]) == 16u);
    for (const One& f : ones) {
        for (const double arg : {a, b, -0.5, 2.5, 10.0}) {
            if ((std::string_view(f.name) == "asin" || std::string_view(f.name) == "acos") && std::fabs(arg) > 1.0) continue;
            if ((std::string_view(f.name) == "log" || std::string_view(f.name) == "log10" || std::string_view(f.name) == "sqrt") && arg < 0.0) continue;
            INFO(f.name << "(" << arg << ")");
            const double got = ev1(std::string(f.name) + "(x)", Point{arg, 0, 0, 0});
            CHECK(bits(got) == bits(f.f(arg)));
        }
        const double got2 = ev1(std::string(f.name) + " ( x * 1 )", p);
        CHECK(bits(got2) == bits(f.f(a)));
    }
    CHECK(bits(ev1("ceil(x)", Point{-0.5, 0, 0, 0})) == bits(std::ceil(-0.5)));
    CHECK(bits(ev1("floor(x)", Point{-0.5, 0, 0, 0})) == bits(-1.0));
    CHECK(ev1("abs(x)", Point{-0.5, 0, 0, 0}) == 0.5);
    CHECK(ev1("floor(x)", Point{2.5, 0, 0, 0}) == 2.0);
    CHECK(ev1("ceil(x)", Point{2.5, 0, 0, 0}) == 3.0);
    CHECK(bits(ev1("atan2(x,y)", p)) == bits(std::atan2(a, b)));
    CHECK(bits(ev1("atan2(y,x)", p)) == bits(std::atan2(b, a)));
    CHECK(bits(ev1("atan2(x,-y)", p)) == bits(std::atan2(a, -b)));
    CHECK(bits(ev1("pow(x,y)", p)) == bits(std::pow(a, b)));
    CHECK(bits(ev1("pow(y,x)", p)) == bits(std::pow(b, a)));
    CHECK(bits(ev1("pow(x,2)", p)) == bits(std::pow(a, 2.0)));
    CHECK(bits(ev1("x**y", p)) == bits(std::pow(a, b)));
    CHECK(bits(ev1("2**0.5")) == bits(std::pow(2.0, 0.5)));
    CHECK(bits(ev1("min(x,y)", p)) == bits(std::fmin(a, b)));
    CHECK(bits(ev1("max(x,y)", p)) == bits(std::fmax(a, b)));
    CHECK(bits(ev1("min(y,x)", p)) == bits(std::fmin(b, a)));
    CHECK(bits(ev1("max(y,x)", p)) == bits(std::fmax(b, a)));
    CHECK(ev1("min(-1,2)") == -1.0);
    CHECK(ev1("max(-1,2)") == 2.0);
    CHECK(bits(ev1("where(x,y,3)", p)) == bits(b));
    CHECK(bits(ev1("where(0,y,x)", p)) == bits(a));
    CHECK(bits(ev1("sin(x)**2+cos(x)**2", p)) == bits(std::pow(std::sin(a), 2.0) + std::pow(std::cos(a), 2.0)));
    CHECK(bits(ev1("sqrt(abs(x-y))", p)) == bits(std::sqrt(std::fabs(a - b))));
    CHECK(bits(ev1("max(min(x,y),-1)", p)) == bits(std::fmax(std::fmin(a, b), -1.0)));
    CHECK(bits(ev1("-sin(x)", p)) == bits(-std::sin(a)));
    CHECK(bits(ev1("2*exp(-x)", p)) == bits(2.0 * std::exp(-a)));
    CHECK(bits(ev1("sin(H)", {}, {{"H", 0.3}})) == bits(std::sin(0.3)));
    const Compiled par = compile("exp(-t/H)", {{"H", 4.0}}, false);
    std::array<double, 1> out{};
    evaluate(par, Point{0, 0, 0, 2.0}, out);
    CHECK(bits(out[0]) == bits(std::exp(-2.0 / 4.0)));
    CHECK(bits(ev1("cos(pi)")) == bits(std::cos(3.14159265358979323846)));
    CHECK(bits(ev1("log(e)")) == bits(std::log(2.71828182845904523536)));
}

TEST_CASE("errors") {
    check_column("foo", 1);
    check_column("1+foo", 3);
    check_column("  1 + foo", 7);
    check_column("sin", 1);
    check_column("x1+1", 1);
    check_column("1+x1", 3);
    check_column("foo(1)", 1);
    check_column("1+Nq", 3);
    check_column("X", 1);
    check_column("2*H", 3);
    check_column("pi(1)", 1);
    check_column("sin(1,2)", 1);
    check_column("1+sin(1,2)", 3);
    check_column("sin()", 1);
    check_column("atan2(1)", 1);
    check_column("pow(1,2,3)", 1);
    check_column("min(1)", 1);
    check_column("max()", 1);
    check_column("where(1,2)", 1);
    check_column("where(1,2,3,4)", 1);
    check_column("sqrt(1,2)", 1);
    check_column("1+", 3);
    check_column("(1", 3);
    check_column("1 2", 3);
    check_column("2x", 2);
    check_column("1)", 2);
    check_column("(1))", 4);
    check_column("()", 2);
    check_column("1+*2", 3);
    check_column("*2", 1);
    check_column("2**", 4);
    check_column("**2", 1);
    check_column("1<", 3);
    check_column("1<2<3", 4);
    check_column("1==2==3", 5);
    check_column("1 $ 2", 3);
    check_column("1 = 2", 3);
    check_column("1 ! 2", 3);
    check_column("1,", 3);
    check_column(",1", 1);
    check_column("1,,2", 3);
    check_column("sin(1", 6);
    check_column("sin(", 5);
    check_column("min(1,)", 7);
    check_column("1.5.2", 4);
    check_column("", 1);
    check_column("   ", 4);
    check_column("x+1", 1, false);
    check_column("1+y", 3, false);
    check_column("2*t+z", 5, false);
    check_column("sin(x)", 5, false);
    check_column("t+1, y", 6, false);
    CHECK_NOTHROW((void)compile("t+H", {{"H", 1.0}}, false));
    CHECK_NOTHROW((void)compile("x+y+z+t", {}, true));
    for (const char* name : {"x", "y", "z", "t", "pi", "e", "sin", "where", "atan2", "log10", "Nx", "Ny", "Nz"}) {
        const Caught r = catch_error([&] { (void)compile("1", {{name, 2.0}}); });
        INFO("constant named " << name << " message: " << r.message);
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 7, "IO-28: ") == 0);
        CHECK(r.message.find(name) != std::string::npos);
    }
    {
        const Caught r = catch_error([&] { (void)compile("x+1", {{"x", 2.0}}); });
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 7, "IO-28: ") == 0);
    }
    const Compiled three = compile("1, 2, 3", {});
    CHECK(three.components == 3);
    {
        std::array<double, 2> small{};
        const Caught r = catch_error([&] { evaluate(three, Point{}, small); });
        INFO("message: " << r.message);
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 7, "IO-28: ") == 0);
    }
    {
        std::vector<float> small(2 * 3 * 4 * 5);
        const Caught r = catch_error([&] { fill(three, {3, 4, 5}, 0.0, small); });
        INFO("message: " << r.message);
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 7, "IO-28: ") == 0);
    }
    {
        std::vector<float> large(4 * 3 * 4 * 5);
        const Caught r = catch_error([&] { fill(three, {3, 4, 5}, 0.0, large); });
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
    }
    CHECK_NOTHROW((void)compile("sin(1)", {}));
    CHECK_NOTHROW((void)compile("1,2", {}));
    CHECK_NOTHROW((void)compile("(1)", {}));
    CHECK_NOTHROW((void)compile("where(1,2,3)", {}));
}

TEST_CASE("fill") {
    {
        const Compiled cp = compile("0.05*(1-(y/H)**2), 0, 0", {{"H", 8.0}});
        REQUIRE(cp.components == 3);
        const std::array<std::uint32_t, 3> shape{4, 9, 2};
        std::vector<float> out(3 * 4 * 9 * 2, -1.0f);
        fill(cp, shape, 0.0, out);
        const std::uint32_t expect_bits[9] = {0x3d4ccccd, 0x3d49999a, 0x3d400000, 0x3d300000, 0x3d19999a, 0x3cf9999a, 0x3cb33333, 0x3c400000, 0x00000000};
        for (std::uint32_t k = 0; k < 2; ++k)
            for (std::uint32_t j = 0; j < 9; ++j)
                for (std::uint32_t i = 0; i < 4; ++i) {
                    const std::size_t n = (static_cast<std::size_t>(k) * 9 + j) * 4 + i;
                    INFO("cell (" << i << "," << j << "," << k << ")");
                    CHECK(bits(out[0 * 72 + n]) == expect_bits[j]);
                    CHECK(bits(out[1 * 72 + n]) == 0u);
                    CHECK(bits(out[2 * 72 + n]) == 0u);
                }
        for (std::uint32_t j = 0; j < 9; ++j) {
            const double y = j;
            CHECK(out[j * 4] == static_cast<float>(0.05 * (1.0 - (y / 8.0) * (y / 8.0))));
        }
    }
    {
        const Compiled cp = compile("x+10*y+100*z+1000*t, Nx*100+Ny*10+Nz", {});
        REQUIRE(cp.components == 2);
        std::vector<float> out(2 * 72, -1.0f);
        fill(cp, {4, 9, 2}, 7.0, out);
        for (std::uint32_t k = 0; k < 2; ++k)
            for (std::uint32_t j = 0; j < 9; ++j)
                for (std::uint32_t i = 0; i < 4; ++i) {
                    const std::size_t n = (static_cast<std::size_t>(k) * 9 + j) * 4 + i;
                    INFO("cell (" << i << "," << j << "," << k << ")");
                    CHECK(out[n] == static_cast<float>(i + 10 * j + 100 * k + 7000));
                    CHECK(out[72 + n] == 492.0f);
                }
    }
    {
        const Compiled cp = compile("16777219, 0.1, 1/3", {});
        std::vector<float> out(3 * 2 * 1 * 1, 0.0f);
        fill(cp, {2, 1, 1}, 0.0, out);
        CHECK(out[0] == 16777220.0f);
        CHECK(out[1] == 16777220.0f);
        CHECK(bits(out[2]) == bits(0.1f));
        CHECK(bits(out[4]) == bits(static_cast<float>(1.0 / 3.0)));
    }
    {
        const double m = 0.01, s = 0.001, factor = 10.0;
        const double t_steps = 25.0;
        const Compiled cp = compile("x+2*y+3*z+t, 1, x", {});
        REQUIRE(cp.components == 3);
        std::vector<float> out(3 * 72, -1.0f);
        fill(cp, {4, 9, 2}, t_steps, out, std::array<double, 3>{m, s, factor});
        const double t = t_steps * s;
        for (std::uint32_t k = 0; k < 2; ++k)
            for (std::uint32_t j = 0; j < 9; ++j)
                for (std::uint32_t i = 0; i < 4; ++i) {
                    const std::size_t n = (static_cast<std::size_t>(k) * 9 + j) * 4 + i;
                    const double x = i * m, y = j * m, z = k * m;
                    INFO("cell (" << i << "," << j << "," << k << ")");
                    CHECK(out[n] == static_cast<float>((x + 2 * y + 3 * z + t) / factor));
                    CHECK(bits(out[72 + n]) == bits(0.1f));
                    CHECK(out[144 + n] == static_cast<float>(x / factor));
                }
        std::vector<float> lat(3 * 72, -1.0f);
        fill(cp, {4, 9, 2}, t_steps, lat);
        CHECK(lat[3] == 28.0f);
        CHECK(out[3] != lat[3]);
    }
    {
        const Compiled cp = compile("sin(x*0.3)+y*z+t", {});
        std::vector<float> a(4 * 9 * 2), b(4 * 9 * 2);
        fill(cp, {4, 9, 2}, 5.0, a);
        fill(cp, {4, 9, 2}, 5.0, b, std::array<double, 3>{1.0, 1.0, 1.0});
        CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    }
    {
        const Compiled cp = compile("Nx", {});
        std::vector<float> out(5 * 3 * 2);
        fill(cp, {5, 3, 2}, 0.0, out, std::array<double, 3>{0.01, 0.001, 1.0});
        CHECK(out[0] == 5.0f);
    }
    {
        const Compiled cp = compile("H*t", {{"H", 0.5}}, false);
        std::vector<float> out(3 * 2 * 2, 0.0f);
        fill(cp, {3, 2, 2}, 6.0, out);
        for (float v : out) CHECK(v == 3.0f);
    }
}

TEST_CASE("fill is thread-count independent") {
    const Compiled cp = compile("sin(x*0.37)+cos(y*1.3)*z+exp(-t/10), where(x<y, sqrt(x*y), -z), x*y*z", {});
    REQUIRE(cp.components == 3);
    const std::array<std::uint32_t, 3> shape{13, 11, 9};
    const std::size_t cells = 13 * 11 * 9;
    std::vector<float> ref(3 * cells, 0.0f);
    fill(cp, shape, 3.0, ref, {}, 1);
    for (const unsigned threads : {7u, 0u, 2u, 64u}) {
        std::vector<float> got(3 * cells, 1.0f);
        fill(cp, shape, 3.0, got, {}, threads);
        INFO("threads = " << threads);
        CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0);
    }
    for (std::uint32_t k = 0; k < 9; ++k)
        for (std::uint32_t j = 0; j < 11; ++j)
            for (std::uint32_t i = 0; i < 13; ++i) {
                std::array<double, 3> v{};
                evaluate(cp, Point{double(i), double(j), double(k), 3.0}, v);
                const std::size_t n = (static_cast<std::size_t>(k) * 11 + j) * 13 + i;
                for (std::size_t c = 0; c < 3; ++c) {
                    INFO("cell (" << i << "," << j << "," << k << ") component " << c);
                    REQUIRE(bits(ref[c * cells + n]) == bits(static_cast<float>(v[c])));
                }
            }
    {
        std::vector<float> a(3 * cells), b(3 * cells);
        fill(cp, shape, 3.0, a, std::array<double, 3>{0.01, 0.001, 10.0}, 1);
        fill(cp, shape, 3.0, b, std::array<double, 3>{0.01, 0.001, 10.0}, 7);
        CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    }
    for (const unsigned threads : {1u, 7u, 0u}) {
        const Compiled bad = compile("sqrt(x-3)", {});
        std::vector<float> out(8 * 3 * 3);
        const Caught r = catch_error([&] { fill(bad, {8, 3, 3}, 0.0, out, {}, threads); });
        INFO("threads = " << threads << " message: " << r.message);
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 7, "IO-28: ") == 0);
        CHECK(r.message.find("value not finite at cell (0, 0, 0)") != std::string::npos);
    }
    for (const unsigned threads : {1u, 3u, 4u, 7u, 0u}) {
        const Compiled bad = compile("where(y+z>=3, 1/0, 0)", {});
        std::vector<float> out(3 * 3 * 4);
        const Caught r = catch_error([&] { fill(bad, {3, 3, 4}, 0.0, out, {}, threads); });
        INFO("threads = " << threads << " message: " << r.message);
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.find("value not finite at cell (0, 2, 1)") != std::string::npos);
    }
    {
        const Compiled bad = compile("1, where(x==2, 0/0, 1)", {});
        std::vector<float> out(2 * 4 * 2 * 2);
        const Caught r = catch_error([&] { fill(bad, {4, 2, 2}, 0.0, out, {}, 3); });
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.find("value not finite at cell (2, 0, 0)") != std::string::npos);
    }
    {
        const Compiled good = compile("where(y+z>=30, 1/0, 0)", {});
        std::vector<float> out(3 * 3 * 4);
        CHECK_NOTHROW(fill(good, {3, 3, 4}, 0.0, out, {}, 7));
        const Compiled good2 = compile("sqrt(x)", {});
        std::vector<float> out2(8 * 3 * 3);
        CHECK_NOTHROW(fill(good2, {8, 3, 3}, 0.0, out2, {}, 7));
    }
}

TEST_CASE("bytes outside printable ASCII are not copied into messages") {
    const std::string texts[] = {"1+\xC3\xA9", std::string("1+\0", 3), std::string("1+\x7F", 3), std::string("1+\x01", 3)};
    const char* hex[] = {"0xC3", "0x00", "0x7F", "0x01"};
    for (int n = 0; n < 4; ++n) {
        const Caught r = catch_error([&] { (void)compile(texts[n], {}); });
        INFO("case " << n << " message: " << r.message);
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 16, "IO-28: column 3:") == 0);
        CHECK(r.message.find(std::string("unexpected byte ") + hex[n]) != std::string::npos);
        bool clean = true;
        for (const char ch : r.message) {
            const unsigned char u = static_cast<unsigned char>(ch);
            if (u < 0x20 || u > 0x7E) clean = false;
        }
        CHECK(clean);
    }
}

TEST_CASE("SI factors of fill must be finite with a non-zero factor") {
    const Compiled cp = compile("x", {});
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::array<double, 3> bad[] = {{1.0, 1.0, 0.0}, {nan, 1.0, 1.0}, {1.0, nan, 1.0}, {1.0, 1.0, nan}, {inf, 1.0, 1.0}, {1.0, 1.0, inf}};
    for (const auto& si : bad) {
        std::vector<float> out(8);
        const Caught r = catch_error([&] { fill(cp, {2, 2, 2}, 0.0, out, si); });
        INFO("m " << si[0] << " s " << si[1] << " factor " << si[2] << " message: " << r.message);
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message == "IO-28: SI factors {m, s, factor} must be finite, factor non-zero");
    }
    std::vector<float> out(8);
    CHECK_NOTHROW(fill(cp, {2, 2, 2}, 0.0, out, std::array<double, 3>{0.5, 1.0, 2.0}));
}

TEST_CASE("float overflow, extents as parameters and nesting limits") {
    std::vector<float> out(8);
    {
        const Caught r = catch_error([&] { fill(compile("1e39", {}), {2, 2, 2}, 0.0, out); });
        REQUIRE(r.thrown);
        CHECK(r.message.find("value not finite at cell (0, 0, 0)") != std::string::npos);
        CHECK_NOTHROW(fill(compile("3e38", {}), {2, 2, 2}, 0.0, out));
    }
    check_column("t+Nx", 3, false);
    check_column("t+Ny", 3, false);
    check_column("t+Nz", 3, false);
    {
        const std::string ok = std::string(99, '(') + "1" + std::string(99, ')');
        CHECK_NOTHROW((void)compile(ok, {}));
        const std::string deep = std::string(101, '(') + "1" + std::string(101, ')');
        const Caught r = catch_error([&] { (void)compile(deep, {}); });
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 14, "IO-28: column ") == 0);
    }
    {
        std::string s;
        for (int n = 0; n < 130; ++n) s += "1+(";
        s += "1" + std::string(130, ')');
        const Caught r = catch_error([&] { (void)compile(s, {}); });
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 14, "IO-28: column ") == 0);
    }
    {
        std::string s = "1";
        for (int n = 1; n < 5000; ++n) s += "+1";
        const Compiled cp = compile(s, {});
        std::array<double, 1> v{};
        evaluate(cp, Point{}, v);
        CHECK(v[0] == 5000.0);
    }
    check_column("1+1e999", 3);
}

TEST_CASE("literals that underflow are accepted, overflow is refused") {
    CHECK(ev1("1e-400") == 0.0);
    CHECK(ev1("2e-324") == 0.0);
    CHECK(bits(ev1("0.0000001e-310")) == bits(1e-317));
    CHECK(bits(ev1("5e-324")) == bits(5e-324));
    CHECK(ev1("1000e-400") == 0.0);
    check_column("1e999", 1);
    check_column("0.001e1004", 1);
    check_column("1+1e400", 3);
}

TEST_CASE("min and max do not hide a NaN") {
    std::array<double, 1> v{};
    evaluate(compile("min(0/0, 1)", {}), Point{}, v);
    CHECK(std::isnan(v[0]));
    evaluate(compile("max(1, 0/0)", {}), Point{}, v);
    CHECK(std::isnan(v[0]));
    evaluate(compile("max(0/0, 1)", {}), Point{}, v);
    CHECK(std::isnan(v[0]));
    evaluate(compile("min(1, 0/0)", {}), Point{}, v);
    CHECK(std::isnan(v[0]));
    CHECK(ev1("min(2, 1)") == 1.0);
    CHECK(ev1("max(2, 1)") == 2.0);
    std::vector<float> out(8 * 3 * 3);
    const Caught r = catch_error([&] { fill(compile("min(sqrt(x-3), 1)", {}), {8, 3, 3}, 0.0, out, {}, 3); });
    REQUIRE(r.thrown);
    CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
    CHECK(r.message.find("value not finite at cell (0, 0, 0)") != std::string::npos);
}

TEST_CASE("a long argument list is an argument-count error at the function name") {
    for (const char* fn : {"min", "sin", "where"}) {
        std::string s = std::string(fn) + "(1";
        for (int n = 1; n < 300; ++n) s += ",1";
        s += ")";
        const Caught r = catch_error([&] { (void)compile(s, {}); });
        INFO(fn << " message: " << r.message);
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 16, "IO-28: column 1:") == 0);
        CHECK(r.message.find("too complex") == std::string::npos);
    }
    std::string s = "1+min(1";
    for (int n = 1; n < 300; ++n) s += ",1";
    s += ")";
    check_column(s, 3);
}

TEST_CASE("constants need a grammar name and a finite value") {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const char* name : {"2x", "a-b", "", "a b", "a.b", "1"}) {
        const Caught r = catch_error([&] { (void)compile("1", {{name, 1.0}}); });
        INFO("constant name [" << name << "] message: " << r.message);
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 7, "IO-28: ") == 0);
        CHECK(r.message.find(name) != std::string::npos);
    }
    for (const double value : {nan, inf, -inf}) {
        const Caught r = catch_error([&] { (void)compile("H", {{"H", value}}); });
        INFO("value " << value << " message: " << r.message);
        REQUIRE(r.thrown);
        CHECK(r.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.message.compare(0, 7, "IO-28: ") == 0);
        CHECK(r.message.find("'H'") != std::string::npos);
    }
    CHECK_NOTHROW((void)compile("_a1+B_2", {{"_a1", 1.0}, {"B_2", 2.0}}));
}
