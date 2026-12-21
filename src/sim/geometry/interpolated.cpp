#include "sim/geometry/interpolated.hpp"

namespace turbolbm::sim::geo {

double link_q(const Shape& shape, const Vec3& xb, const Vec3& c, double scale) {
    const auto sd = [&](double l) { return shape.sd(Vec3{(xb[0] + l * c[0]) * scale, (xb[1] + l * c[1]) * scale, (xb[2] + l * c[2]) * scale}); };
    if (sd(1.0) > 0.0) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (sd(mid) > 0.0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

}
