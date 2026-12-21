#include "model/subgrid_wale/wale_ref.hpp"

#include <algorithm>
#include <cmath>

namespace turbolbm::model::wale {

double ddx(const Side& minus, double q0, const Side& plus) {
    using N = Nb;
    if (minus.kind == N::node && plus.kind == N::node) return (plus.v1 - minus.v1) / 2.0;
    if (minus.kind == N::node && plus.kind == N::wall) return 4.0 / 3.0 * plus.v1 - q0 - minus.v1 / 3.0;
    if (minus.kind == N::wall && plus.kind == N::node) return plus.v1 / 3.0 + q0 - 4.0 / 3.0 * minus.v1;
    if (minus.kind == N::wall && plus.kind == N::wall) return plus.v1 - minus.v1;
    if (minus.kind == N::node && plus.kind == N::absent) return minus.far_node ? (3.0 * q0 - 4.0 * minus.v1 + minus.v2) / 2.0 : q0 - minus.v1;
    if (minus.kind == N::absent && plus.kind == N::node) return plus.far_node ? (-3.0 * q0 + 4.0 * plus.v1 - plus.v2) / 2.0 : plus.v1 - q0;
    if (minus.kind == N::wall && plus.kind == N::absent) return 2.0 * (q0 - minus.v1);
    if (minus.kind == N::absent && plus.kind == N::wall) return 2.0 * (plus.v1 - q0);
    return 0.0;
}

double op_reference(const double g[3][3]) {
    double g2[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += g[i][k] * g[k][j];
            g2[i][j] = s;
        }
    const double third_trace = (g2[0][0] + g2[1][1] + g2[2][2]) / 3.0;
    double a = 0.0, b = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const double s = 0.5 * (g[i][j] + g[j][i]);
            const double sd = 0.5 * (g2[i][j] + g2[j][i]) - (i == j ? third_trace : 0.0);
            a += s * s;
            b += sd * sd;
        }
    if (a == 0.0 && b == 0.0) return 0.0;
    return std::pow(b, 1.5) / (std::pow(a, 2.5) + std::pow(b, 1.25));
}

float op_device(const float g[3][3]) {
    float G = 0.0f;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const float a = std::fabs(g[i][j]);
            G = (a > G || std::isnan(a)) ? a : G;
        }
    if (!(G >= 0.0f)) return G;
    if (G == 0.0f) return 0.0f;
    float h[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) h[i][j] = g[i][j] / G;
    float h2[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float s = h[i][0] * h[0][j];
            s += h[i][1] * h[1][j];
            s += h[i][2] * h[2][j];
            h2[i][j] = s;
        }
    const float third_trace = (h2[0][0] + h2[1][1] + h2[2][2]) * (1.0f / 3.0f);
    float a = 0.0f, b = 0.0f;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const float s = 0.5f * (h[i][j] + h[j][i]);
            const float sd = 0.5f * (h2[i][j] + h2[j][i]) - (i == j ? third_trace : 0.0f);
            a += s * s;
            b += sd * sd;
        }
    const float sb = std::sqrt(b);
    return G * (b * sb) / (a * a * std::sqrt(a) + b * std::sqrt(sb));
}

double nu_t(double cw, const double g[3][3]) { return cw * cw * op_reference(g); }

float omega(float omega0, float nu) { return omega0 / (1.0f + 3.0f * omega0 * nu); }

}
