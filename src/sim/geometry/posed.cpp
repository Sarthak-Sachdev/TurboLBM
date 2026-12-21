#include "sim/geometry/posed.hpp"

#include <cmath>
#include <utility>

namespace turbolbm::sim::geo {

Vec3 rotate_about(int axis, double angle, const Vec3& v) {
    const std::size_t u = static_cast<std::size_t>((axis + 1) % 3), w = static_cast<std::size_t>((axis + 2) % 3);
    const double c = std::cos(angle), s = std::sin(angle);
    Vec3 out = v;
    out[u] = v[u] * c - v[w] * s;
    out[w] = v[u] * s + v[w] * c;
    return out;
}

namespace {

class Posed final : public Shape {
public:
    Posed(ShapePtr declared, const Vec3& P, int axis, double theta, const Vec3& X) : base_(std::move(declared)), P_(P), X_(X), axis_(axis), theta_(theta) {}
    double sd(const Vec3& p) const override { return base_->sd(back(p)); }
    bool inside(const Vec3& p, double tol) const override { return base_->inside(back(p), tol); }

private:
    Vec3 back(const Vec3& p) const {
        const Vec3 d{p[0] - X_[0] - P_[0], p[1] - X_[1] - P_[1], p[2] - X_[2] - P_[2]};
        if (theta_ == 0.0) return {P_[0] + d[0], P_[1] + d[1], P_[2] + d[2]};
        const Vec3 r = rotate_about(axis_, -theta_, d);
        return {P_[0] + r[0], P_[1] + r[1], P_[2] + r[2]};
    }
    ShapePtr base_;
    Vec3 P_, X_;
    int axis_;
    double theta_;
};

}

ShapePtr posed(ShapePtr declared, const Vec3& P, int axis, double theta, const Vec3& X) { return std::make_shared<Posed>(std::move(declared), P, axis, theta, X); }

}
