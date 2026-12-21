#include "model/free_surface/plic.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace turbolbm::model::fs {
namespace {

struct Reduced {
    double n1, n2, n3, S;
};

Reduced reduce(const std::array<double, 3>& n) {
    std::array<double, 3> a{std::abs(n[0]), std::abs(n[1]), std::abs(n[2])};
    std::sort(a.begin(), a.end());
    return {a[0], a[1], a[2], std::abs(n[0]) + std::abs(n[1]) + std::abs(n[2])};
}

double forward_reduced(double d, double n1, double n2, double n3) {
    if (d <= 0.0) return 0.0;
    if (d < n1) return d * d * d / (6.0 * n1 * n2 * n3);
    if (d <= n2) return (3.0 * d * d - 3.0 * d * n1 + n1 * n1) / (6.0 * n2 * n3);
    const double lim = std::min(n1 + n2, n3);
    const double e2 = d - n2, e3 = std::max(d - n3, 0.0);
    const double qd = 3.0 * d * d - 3.0 * d * n1 + n1 * n1 - (e2 * e2 * e2 + e3 * e3 * e3) / n1;
    if (d <= lim) return qd / (6.0 * n2 * n3);
    if (d <= n3) return (d - 0.5 * (n1 + n2)) / n3;
    return qd / (6.0 * n2 * n3);
}

double f_trig(double x, double y, double a, double b, double c) {
    const double r2 = x * x + y * y;
    return c - 2.0 * (a + b * std::cbrt(r2)) / std::pow(r2, 1.0 / 6.0) * std::sin(std::numbers::pi / 6.0 - std::atan2(y, x) / 3.0);
}

double d3_root(double V, double n1, double n2, double n3) {
    const double x = 81.0 * n1 * n2 * (n1 + n2 - 2.0 * V * n3);
    const double y = std::sqrt(std::max(23328.0 * std::pow(n1 * n2, 3) - x * x, 0.0));
    return f_trig(x, y, std::cbrt(54.0) * n1 * n2, 1.0 / std::cbrt(432.0), n1 + n2);
}

double d4_root(double V, double n1, double n2, double n3) {
    const double s = n1 + n2 + n3;
    const double t = 9.0 * s * s - 18.0;
    const double x = std::max(324.0 * n1 * n2 * n3 * (1.0 - 2.0 * V), static_cast<double>(std::numeric_limits<float>::min()));
    const double y = std::sqrt(std::max(4.0 * t * t * t - x * x, 0.0));
    return f_trig(x, y, t / std::cbrt(864.0), 1.0 / std::cbrt(3456.0), 0.5 * s);
}

}

double plic_volume(double d0, std::array<double, 3> n) {
    const Reduced r = reduce(n);
    const double d = r.S / 2.0 - std::abs(d0);
    const double V = std::clamp(forward_reduced(d, r.n1, r.n2, r.n3), 0.0, 0.5);
    if (d0 > 0.0) return 1.0 - V;
    if (d0 < 0.0) return V;
    return 0.5;
}

double plic_d0_analytic(double V0, std::array<double, 3> n) {
    const Reduced r = reduce(n);
    const double V = 0.5 - std::abs(V0 - 0.5);
    double d;
    if (r.n1 + r.n2 <= 2.0 * V * r.n3) {
        d = V * r.n3 + 0.5 * (r.n1 + r.n2);
    } else if (3.0 * r.n2 * (2.0 * V * r.n3 + r.n1 - r.n2) <= r.n1 * r.n1 && r.n1 * r.n1 <= 6.0 * V * r.n2 * r.n3) {
        d = 0.5 * r.n1 + std::sqrt(std::max(2.0 * V * r.n2 * r.n3 - r.n1 * r.n1 / 12.0, 0.0));
    } else if (6.0 * V * r.n2 * r.n3 < r.n1 * r.n1) {
        d = std::cbrt(6.0 * V * r.n1 * r.n2 * r.n3);
    } else {
        const double d3 = d3_root(V, r.n1, r.n2, r.n3);
        d = d3 <= r.n3 ? d3 : d4_root(V, r.n1, r.n2, r.n3);
    }
    const double sgn = V0 > 0.5 ? 1.0 : (V0 < 0.5 ? -1.0 : 0.0);
    return sgn * (r.S / 2.0 - d);
}

}
