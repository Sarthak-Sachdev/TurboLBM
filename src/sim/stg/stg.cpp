#include "sim/stg/stg.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>

#include "base/error.hpp"

namespace turbolbm::sim::stg {

namespace {

[[noreturn]] void bad_arg(const std::string& msg) {
    throw Error(ErrorKind::InvalidArgument, "SyntheticTurbulence: " + msg);
}

std::string lower_str(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

}

PreparedStg build_stg_params(
    const turbolbm::SyntheticTurbulence& spec,
    int dim,
    std::array<std::uint32_t, 3> root_shape,
    std::array<bool, 3> periodic,
    double dx_eff) {
    if (dim != 2 && dim != 3) bad_arg("dimension must be 2 or 3");
    const std::string mode = lower_str(spec.mode);
    if (mode != "force" && mode != "velocity") {
        bad_arg("mode must be 'force' or 'velocity', got '" + spec.mode + "'");
    }
    if (spec.n_modes < 1 || spec.n_modes > kMaxModes) {
        bad_arg("n_modes must be in [1, " + std::to_string(kMaxModes) + "], got " + std::to_string(spec.n_modes));
    }
    if (!std::isfinite(spec.intensity) || spec.intensity < 0.0) {
        bad_arg("intensity must be finite and >= 0");
    }
    if (!std::isfinite(spec.length_scale) || spec.length_scale <= 0.0) {
        bad_arg("length_scale must be finite and > 0");
    }
    if (!std::isfinite(spec.force_gain) || spec.force_gain < 0.0) {
        bad_arg("force_gain must be finite and >= 0");
    }
    for (int a = 0; a < 3; ++a) {
        const auto s = static_cast<std::size_t>(a);
        if (!std::isfinite(spec.lo[s]) || !std::isfinite(spec.hi[s]) || !std::isfinite(spec.convection[s]) || !std::isfinite(spec.ramp[s])) {
            bad_arg("lo, hi, convection, and ramp must be finite");
        }
        if (a < dim && spec.lo[s] > spec.hi[s]) {
            bad_arg("lo must be <= hi on axis " + std::to_string(a));
        }
        if (spec.ramp[s] < 0.0) {
            bad_arg("ramp must be >= 0 on axis " + std::to_string(a));
        }
    }
    if (dim == 2 && spec.convection[2] != 0.0) {
        bad_arg("convection z component must be 0 in 2D");
    }

    const bool is_force = (mode == "force");
    std::array<double, 3> lo = spec.lo;
    std::array<double, 3> hi = spec.hi;
    std::array<double, 3> ramp = spec.ramp;
    if (dim == 2) {
        lo[2] = -1.0;
        hi[2] = 1.0;
        ramp[2] = 0.0;
    }

    const double uc_x = spec.convection[0];
    const double uc_y = spec.convection[1];
    const double uc_z = (dim == 3) ? spec.convection[2] : 0.0;
    const double uc_mag = std::sqrt(uc_x * uc_x + uc_y * uc_y + uc_z * uc_z);

    int flow_ax = 0;
    double best_uc = std::fabs(uc_x);
    if (std::fabs(uc_y) > best_uc) { flow_ax = 1; best_uc = std::fabs(uc_y); }
    if (dim == 3 && std::fabs(uc_z) > best_uc) { flow_ax = 2; best_uc = std::fabs(uc_z); }

    const bool any_ramp = (ramp[0] > 0.0 || ramp[1] > 0.0 || ramp[2] > 0.0);
    if (is_force && !any_ramp) {
        const double len = hi[static_cast<std::size_t>(flow_ax)] - lo[static_cast<std::size_t>(flow_ax)];
        if (len > 0.0) ramp[static_cast<std::size_t>(flow_ax)] = 0.25 * len;
    }
    for (int a = 0; a < dim; ++a) {
        const auto s = static_cast<std::size_t>(a);
        const double half_len = 0.5 * (hi[s] - lo[s]);
        if (ramp[s] > half_len) ramp[s] = half_len;
    }

    for (int a = 0; a < dim; ++a) {
        const auto s = static_cast<std::size_t>(a);
        if (periodic[s] && ramp[s] == 0.0 && lo[s] <= 0.0 && hi[s] >= static_cast<double>(root_shape[s]) - 1.0) {
            lo[s] -= 2.0;
            hi[s] += 2.0;
        }
    }

    const double u_rms = spec.intensity * (uc_mag > 0.0 ? uc_mag : 1.0);
    double amp_root = u_rms;
    if (is_force) {
        if (uc_mag > 0.0 && best_uc > 0.0) {
            const auto sf = static_cast<std::size_t>(flow_ax);
            const double l_eff = std::max(1.0, (hi[sf] - lo[sf]) - ramp[sf]);
            const double t_eff = l_eff / best_uc;
            amp_root = spec.force_gain * u_rms / t_eff;
        } else {
            amp_root = spec.force_gain * u_rms;
        }
    }

    constexpr double kTwoPi = 2.0 * std::numbers::pi;
    const double ke = 0.7468342002221229 / spec.length_scale;
    const double l_box_max = std::max({
        hi[0] - lo[0],
        hi[1] - lo[1],
        dim == 3 ? (hi[2] - lo[2]) : 0.0,
        4.0 * spec.length_scale
    });
    const double k_min = std::max(0.25 * ke, kTwoPi / std::max(1.0, l_box_max));
    const double k_nyq = std::numbers::pi / std::max(0.125, 2.0 * dx_eff);
    const double k_max = std::max(k_min * 1.5, std::min(k_nyq, 8.0 * ke));
    const double log_ratio = std::log(k_max / k_min);

    std::mt19937_64 rng(spec.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> u_ang(0.0, kTwoPi);
    std::normal_distribution<double> n01(0.0, 1.0);

    const std::uint32_t nm = spec.n_modes;
    std::vector<std::array<double, 3>> kv(nm);
    std::vector<std::array<double, 3>> sv(nm);
    std::vector<double> om(nm);
    std::vector<double> ph(nm);
    std::vector<double> ek_dk(nm);

    double sum_e = 0.0;
    for (std::uint32_t m = 0; m < nm; ++m) {
        const double frac = (static_cast<double>(m) + 0.5) / static_cast<double>(nm);
        const double km_target = k_min * std::exp(frac * log_ratio);
        const double dk = km_target * log_ratio / static_cast<double>(nm);

        std::array<double, 3> kvec{0.0, 0.0, 0.0};
        if (dim == 2) {
            const double th = u_ang(rng);
            kvec = {km_target * std::cos(th), km_target * std::sin(th), 0.0};
        } else {
            const double cz = 2.0 * u01(rng) - 1.0;
            const double sz = std::sqrt(std::max(0.0, 1.0 - cz * cz));
            const double phi = u_ang(rng);
            kvec = {km_target * sz * std::cos(phi), km_target * sz * std::sin(phi), km_target * cz};
        }

        for (int a = 0; a < dim; ++a) {
            const auto s = static_cast<std::size_t>(a);
            if (periodic[s] && root_shape[s] > 0) {
                const double k_fund = kTwoPi / static_cast<double>(root_shape[s]);
                kvec[s] = std::round(kvec[s] / k_fund) * k_fund;
            }
        }
        double km = std::sqrt(kvec[0] * kvec[0] + kvec[1] * kvec[1] + kvec[2] * kvec[2]);
        if (km < 1e-6) {
            for (int a = 0; a < dim; ++a) {
                const auto s = static_cast<std::size_t>(a);
                if (periodic[s] && root_shape[s] > 0) {
                    kvec[s] = kTwoPi / static_cast<double>(root_shape[s]);
                    break;
                }
            }
            km = std::sqrt(kvec[0] * kvec[0] + kvec[1] * kvec[1] + kvec[2] * kvec[2]);
            if (km < 1e-6) {
                kvec[0] = km_target;
                km = km_target;
            }
        }
        const std::array<double, 3> khat{kvec[0] / km, kvec[1] / km, kvec[2] / km};

        std::array<double, 3> sig{0.0, 0.0, 0.0};
        if (dim == 2) {
            const double sign = (u01(rng) < 0.5) ? -1.0 : 1.0;
            sig = {-sign * khat[1], sign * khat[0], 0.0};
        } else {
            for (int attempt = 0; attempt < 16; ++attempt) {
                const double cz = 2.0 * u01(rng) - 1.0;
                const double sz = std::sqrt(std::max(0.0, 1.0 - cz * cz));
                const double phi = u_ang(rng);
                const std::array<double, 3> xi{sz * std::cos(phi), sz * std::sin(phi), cz};
                const double dot = xi[0] * khat[0] + xi[1] * khat[1] + xi[2] * khat[2];
                std::array<double, 3> perp{xi[0] - dot * khat[0], xi[1] - dot * khat[1], xi[2] - dot * khat[2]};
                const double pn = std::sqrt(perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]);
                if (pn > 1e-3) {
                    sig = {perp[0] / pn, perp[1] / pn, perp[2] / pn};
                    break;
                }
            }
        }

        const double r = km / ke;
        const double r2 = r * r;
        const double pao = std::exp(-2.0 * (km / k_max) * (km / k_max));
        const double e_k = (r2 * r2) / std::pow(1.0 + r2, 17.0 / 6.0) * pao;
        ek_dk[m] = std::max(1e-30, e_k * dk);
        sum_e += ek_dk[m];

        kv[m] = kvec;
        sv[m] = sig;
        om[m] = 0.5 * u_rms * km * n01(rng);
        ph[m] = u_ang(rng);
    }

    PreparedStg out;
    out.is_force = is_force;
    out.amp_root = amp_root;
    out.u_rms = u_rms;
    out.n_modes = nm;
    out.uc = {uc_x, uc_y, uc_z};
    out.meta = {
        lo[0], lo[1], lo[2],
        hi[0], hi[1], hi[2],
        ramp[0], ramp[1], ramp[2],
        0.0, 0.0, 0.0,
        1.0,
        1.0,
        amp_root,
        static_cast<double>(nm)
    };

    out.modes.assign(kModesLen, 0.0);
    const double norm_factor = 2.0 * static_cast<double>(dim);
    for (std::uint32_t m = 0; m < nm; ++m) {
        const double q = std::sqrt(norm_factor * ek_dk[m] / sum_e);
        const std::size_t b = 8u * m;
        out.modes[b + 0] = kv[m][0];
        out.modes[b + 1] = kv[m][1];
        out.modes[b + 2] = (dim == 3) ? kv[m][2] : 0.0;
        out.modes[b + 3] = om[m];
        out.modes[b + 4] = q * sv[m][0];
        out.modes[b + 5] = q * sv[m][1];
        out.modes[b + 6] = (dim == 3) ? (q * sv[m][2]) : 0.0;
        out.modes[b + 7] = ph[m];
    }
    return out;
}

std::vector<double> scale_stg_meta(
    const std::vector<double>& root_meta,
    const refine::PatchGeometry& pg,
    int dim,
    bool is_force_mode) {
    std::vector<double> m = root_meta;
    if (m.size() < kMetaLen) return m;
    for (int a = 0; a < 3; ++a) {
        const auto s = static_cast<std::size_t>(a);
        if (a < dim) {
            m[9 + s] = pg.cell_lo_0[s] + (0.5 - static_cast<double>(pg.pad_lo[s])) * pg.dx;
        } else {
            m[9 + s] = 0.0;
        }
    }
    m[12] = pg.dx;
    m[13] = pg.dx;
    if (is_force_mode && pg.level > 0) {
        const double scale = static_cast<double>(1ull << pg.level);
        m[14] /= scale;
    }
    return m;
}

}
