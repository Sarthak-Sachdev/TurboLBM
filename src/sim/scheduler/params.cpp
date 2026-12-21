#include "sim/scheduler/params.hpp"

#include <cmath>
#include <cstdio>
#include <string>

#include "base/error.hpp"

namespace turbolbm::sim {

namespace {

std::string g9(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.9g", v);
    return buf;
}

[[noreturn]] void fail(std::string_view module, const model::ParamDecl& d, const std::string& what) {
    throw Error(ErrorKind::Configuration, "module '" + std::string(module) + "', parameter '" + d.name + "': " + what);
}

void check_point(const std::vector<double>& v, const model::ParamDecl& d, std::string_view module, const std::string& where, bool two_d) {
    if (v.size() != d.len) fail(module, d, where + " has " + std::to_string(v.size()) + " component(s), the parameter has " + std::to_string(d.len));
    if (two_d && d.force && v.size() == 3 && v[2] != 0.0)
        throw Error(ErrorKind::Configuration, "CORE-10: parameter '" + d.name + "' of module '" + std::string(module) + "' has z component " + g9(v[2]) + " on a two-dimensional lattice (" + where + ")");
    for (const double x : v) {
        if (!std::isfinite(x)) fail(module, d, where + " is not finite");
        if (d.type == model::ParamType::i32 && (x != std::floor(x) || x < -2147483648.0 || x > 2147483647.0)) fail(module, d, where + " is not an int32 value");
        if (d.type != model::ParamType::i32 && !std::isfinite(static_cast<float>(x))) fail(module, d, where + " overflows float32");
        if (const char* why = model::range_violation(d, x)) fail(module, d, where + ": value " + std::to_string(x) + " " + why);
    }
}

}

std::vector<double> evaluate(const ParamTable& t, std::uint64_t at) {
    const double x = static_cast<double>(at);
    if (t.times.size() == 1 || x <= t.times.front()) return t.values.front();
    if (x >= t.times.back()) return t.values.back();
    std::size_t i = 0;
    while (t.times[i + 1] <= x) ++i;
    const double w = (x - t.times[i]) / (t.times[i + 1] - t.times[i]);
    std::vector<double> v(t.values[i].size());
    for (std::size_t c = 0; c < v.size(); ++c) v[c] = t.values[i][c] + (t.values[i + 1][c] - t.values[i][c]) * w;
    return v;
}

void check_table(const ParamTable& t, const model::ParamDecl& d, std::string_view module, bool two_d) {
    if (d.type == model::ParamType::i32) fail(module, d, "a time table is not allowed for an i32 parameter");
    if (d.type == model::ParamType::f32_array) fail(module, d, "a time table is not allowed for an array parameter");
    if (t.times.empty()) fail(module, d, "the table is empty");
    if (t.times.size() != t.values.size())
        fail(module, d, "the table has " + std::to_string(t.times.size()) + " time(s) and " + std::to_string(t.values.size()) + " value(s)");
    for (std::size_t i = 0; i < t.times.size(); ++i) {
        if (!std::isfinite(t.times[i])) fail(module, d, "table time " + std::to_string(i) + " is not finite");
        if (i > 0 && !(t.times[i] > t.times[i - 1])) fail(module, d, "the table times are not strictly increasing at point " + std::to_string(i));
        check_point(t.values[i], d, module, "table point " + std::to_string(i), two_d);
    }
}

void check_constant(const std::vector<double>& v, const model::ParamDecl& d, std::string_view module, bool two_d) { check_point(v, d, module, "the value", two_d); }

}
