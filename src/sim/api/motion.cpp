#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <iterator>
#include <utility>

#include "base/error.hpp"
#include "sim/api/impl.hpp"
#include "sim/api/support.hpp"

namespace turbolbm {

namespace sa = turbolbm::sim::api;
namespace geo = turbolbm::sim::geo;
using turbolbm::Error;
using turbolbm::ErrorKind;
using Vec3 = std::array<double, 3>;

namespace {

[[noreturn]] void bad(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, msg); }

std::size_t segment_of(const std::vector<double>& t, double x) {
    const std::size_t i = static_cast<std::size_t>(std::upper_bound(t.begin(), t.end(), x) - t.begin());
    return std::min(i == 0 ? std::size_t{0} : i - 1, t.size() - 2);
}
double lerp_at(const std::vector<double>& t, double v0, double v1, std::size_t i, double x) { return v0 + (v1 - v0) * ((x - t[i]) / (t[i + 1] - t[i])); }

Vec3 eval_X(const Motion& m, double t) {
    if (m.position_fn) {
        Vec3 r = m.position_fn(t * m.time_unit);
        for (double& c : r) c /= m.length_unit;
        return r;
    }
    if (m.position.empty()) return {0.0, 0.0, 0.0};
    if (m.position.size() == 1 || t <= m.times.front()) return m.position.front();
    if (t >= m.times.back()) return m.position.back();
    const std::size_t i = segment_of(m.times, t);
    Vec3 r{};
    for (std::size_t a = 0; a < 3; ++a) r[a] = lerp_at(m.times, m.position[i][a], m.position[i + 1][a], i, t);
    return r;
}

double eval_theta(const Motion& m, double t) {
    if (m.angle_fn) return m.angle_fn(t * m.time_unit);
    if (m.angle.empty()) return 0.0;
    if (m.angle.size() == 1 || t <= m.times.front()) return m.angle.front();
    if (t >= m.times.back()) return m.angle.back();
    const std::size_t i = segment_of(m.times, t);
    return lerp_at(m.times, m.angle[i], m.angle[i + 1], i, t);
}

double norm3(const Vec3& a, const Vec3& b) {
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return std::sqrt(x * x + y * y + z * z);
}

bool within_two(const std::vector<std::uint64_t>& a, const std::vector<std::uint64_t>& b, const std::array<std::uint32_t, 3>& S, const std::array<bool, 3>& per) {
    if (a.empty() || b.empty()) return false;
    const std::uint64_t plane = static_cast<std::uint64_t>(S[0]) * S[1];
    for (const std::uint64_t n : a) {
        const std::int64_t c[3] = {static_cast<std::int64_t>(n % S[0]), static_cast<std::int64_t>((n / S[0]) % S[1]), static_cast<std::int64_t>(n / plane)};
        for (std::int64_t dz = -1; dz <= 1; ++dz)
            for (std::int64_t dy = -1; dy <= 1; ++dy)
                for (std::int64_t dx = -1; dx <= 1; ++dx) {
                    const std::int64_t d[3] = {dx, dy, dz};
                    std::uint64_t idx = 0, stride = 1;
                    bool ok = true;
                    for (std::size_t q = 0; q < 3; ++q) {
                        std::int64_t p = c[q] + d[q];
                        const std::int64_t g = S[q];
                        if (per[q]) p = ((p % g) + g) % g;
                        else if (p < 0 || p >= g) ok = false;
                        idx += static_cast<std::uint64_t>(p) * stride;
                        stride *= S[q];
                    }
                    if (ok && std::binary_search(b.begin(), b.end(), idx)) return true;
                }
    }
    return false;
}

double wrap_into(double v, double g) { return v - g * std::floor(v / g); }

void check_motion(const Motion& m) {
    if (m.axis < 0 || m.axis > 2) bad("IO-6: the rotation axis of a motion must be 0, 1 or 2");
    if (!(std::isfinite(m.threshold) && m.threshold > 0.0 && m.threshold < 1.0)) bad("IO-6: the re-voxelisation threshold must lie in (0, 1) cell");
    for (const double v : m.point)
        if (!std::isfinite(v)) bad("IO-6: the point of the rotation axis must be finite");
    if (!(std::isfinite(m.time_unit) && m.time_unit > 0.0 && std::isfinite(m.length_unit) && m.length_unit > 0.0)) bad("IO-6: the units of a callable motion must be finite and positive");
    const bool table = !m.position.empty() || !m.angle.empty();
    if (m.position_fn && !m.position.empty()) bad("IO-6: the position of a motion is a table or a callable, not both");
    if (m.angle_fn && !m.angle.empty()) bad("IO-6: the angle of a motion is a table or a callable, not both");
    if (m.position_fn && m.position_name.empty()) bad("IO-19: a callable position needs a name (it is stored in checkpoints by name)");
    if (m.angle_fn && m.angle_name.empty()) bad("IO-19: a callable angle needs a name (it is stored in checkpoints by name)");
    if (table) {
        if (m.times.empty()) bad("IO-6: a motion table needs at least one time");
        for (std::size_t i = 0; i < m.times.size(); ++i) {
            if (!std::isfinite(m.times[i])) bad("IO-6: the times of a motion table must be finite");
            if (i > 0 && !(m.times[i] > m.times[i - 1])) bad("IO-6: the times of a motion table must be strictly increasing");
        }
        if (!m.position.empty() && m.position.size() != m.times.size()) bad("IO-6: a motion table has " + std::to_string(m.times.size()) + " times and " + std::to_string(m.position.size()) + " positions");
        if (!m.angle.empty() && m.angle.size() != m.times.size()) bad("IO-6: a motion table has " + std::to_string(m.times.size()) + " times and " + std::to_string(m.angle.size()) + " angles");
        for (const Vec3& p : m.position)
            for (const double v : p)
                if (!std::isfinite(v)) bad("IO-6: the positions of a motion table must be finite");
        for (const double v : m.angle)
            if (!std::isfinite(v)) bad("IO-6: the angles of a motion table must be finite");
    }
}

}

Body Simulation::Impl::geometry_add_moving(const ShapeSpec& shape, const Motion& motion, bool force_body, std::optional<double> temperature) {
    require_open("geometry_add_moving");
    if (temperature && !std::isfinite(*temperature)) bad("IO-29: the temperature of a moving body must be finite");
    if (opt.wall_mode != "one_step") throw Error(ErrorKind::Configuration, "IO-6: a moving body needs the wall mode one_step (wall_mode is '" + opt.wall_mode + "')");
    if (moving.size() >= 3) bad("IO-6: more than 3 moving bodies are not supported (body ids 1 to 3)");
    if (shape.si && !units) bad("IO-2: a shape given in SI units needs the units option");
    if (has_mesh(shape)) bad("IO-4: a moving body cannot be a mesh or contain one (IO-6 with meshes is not implemented)");
    check_motion(motion);
    {
        std::vector<std::string> names;
        for (const MovingBody& o : moving) {
            if (o.motion.position_fn) names.push_back(o.motion.position_name);
            if (o.motion.angle_fn) names.push_back(o.motion.angle_name);
        }
        const std::pair<bool, const std::string*> mine[2] = {{static_cast<bool>(motion.position_fn), &motion.position_name}, {static_cast<bool>(motion.angle_fn), &motion.angle_name}};
        for (const auto& c : mine) {
            if (!c.first) continue;
            if (std::find(names.begin(), names.end(), *c.second) != names.end())
                bad("IO-19: the callable name \"" + *c.second + "\" is used twice (a name stands for one callable over all bodies and roles, because a restart gives the callables by name)");
            names.push_back(*c.second);
        }
    }
    MovingBody mb;
    mb.declared = build_shape(shape);
    mb.shape = shape;
    mb.motion = motion;
    mb.force = force_body;
    mb.scale = shape.si ? units->m() : 1.0;
    mb.slot = static_cast<std::uint32_t>(moving.size() + 1);
    mb.temperature = temperature;
    GeomDecl g;
    g.shape = shape;
    g.kind = "moving_wall";
    g.velocity = std::array<double, 3>{0.0, 0.0, 0.0};
    g.motion = moving.size();
    g.temperature = temperature;
    BodyInfo info;
    info.slot = mb.slot;
    info.force = force_body;
    geoms.push_back(std::move(g));
    bodies.push_back(info);
    ops.push_back(Op{true, geoms.size() - 1});
    mb.body = static_cast<std::uint32_t>(bodies.size());
    moving.push_back(std::move(mb));
    Body b;
    b.id = static_cast<std::uint32_t>(bodies.size());
    return b;
}

void Simulation::Impl::moving_finalise(const std::vector<std::uint8_t>& owner, const std::vector<std::uint8_t>& kind, const std::vector<std::uint8_t>& kind_before) {
    const std::array<std::uint32_t, 3>& S = opt.shape;
    for (MovingBody& b : moving) {
        b.cells.clear();
        for (std::size_t n = 0; n < owner.size(); ++n) {
            if (owner[n] != b.slot) continue;
            if (kind[n] != kind_before[n])
                bad("IO-6: moving body " + std::to_string(b.body) + " overlaps the boundary layer of a non-periodic face at its initial position (cell " + std::to_string(n % S[0]) + ", " + std::to_string((n / S[0]) % S[1]) + ", " + std::to_string(n / (static_cast<std::size_t>(S[0]) * S[1])) + ")");
            if (kind[n] == 2) b.cells.push_back(n);
        }
        const Vec3 X0 = eval_X(b.motion, 0.0);
        b.Xv = X0;
        b.thv = eval_theta(b.motion, 0.0);
        b.tv = 0;
        const std::array<bool, 3> per = periodic_axes();
        const Vec3 pivot{b.motion.point[0] + X0[0], b.motion.point[1] + X0[1], b.motion.point[2] + X0[2]};
        const auto coords = [&](std::uint64_t n) { return Vec3{static_cast<double>(n % S[0]), static_cast<double>((n / S[0]) % S[1]), static_cast<double>(n / (static_cast<std::uint64_t>(S[0]) * S[1]))}; };
        const auto image = [&](double d, std::size_t a) { return per[a] ? d - static_cast<double>(S[a]) * std::round(d / static_cast<double>(S[a])) : d; };
        Vec3 ctr{};
        if (!b.cells.empty()) {
            const Vec3 c0 = coords(b.cells.front());
            Vec3 sum{};
            for (const std::uint64_t n : b.cells) {
                const Vec3 c = coords(n);
                for (std::size_t a = 0; a < 3; ++a) sum[a] += image(c[a] - c0[a], a);
            }
            for (std::size_t a = 0; a < 3; ++a) ctr[a] = c0[a] + sum[a] / static_cast<double>(b.cells.size());
        } else {
            ctr = pivot;
        }
        double r2 = 0.0;
        const std::size_t u = static_cast<std::size_t>((b.motion.axis + 1) % 3), w = static_cast<std::size_t>((b.motion.axis + 2) % 3);
        for (const std::uint64_t n : b.cells) {
            const Vec3 c = coords(n);
            double d[3];
            for (std::size_t a = 0; a < 3; ++a) d[a] = ctr[a] + image(c[a] - ctr[a], a) - pivot[a];
            r2 = std::max(r2, d[u] * d[u] + d[w] * d[w]);
        }
        b.r_max = (b.cells.empty() ? 0.0 : std::sqrt(r2)) + (dim == 2 ? 0.5 * std::sqrt(2.0) : 0.5 * std::sqrt(3.0));
        b.ctr = ctr;
        Vec3 R0 = ctr;
        for (std::size_t a = 0; a < 3; ++a)
            if (per[a]) R0[a] -= static_cast<double>(S[a]) * std::floor(R0[a] / static_cast<double>(S[a]));
        bodies[b.body - 1].R = R0;
    }
    for (std::size_t i = 0; i < moving.size(); ++i)
        for (std::size_t j = i + 1; j < moving.size(); ++j)
            if (within_two(moving[i].cells, moving[j].cells, S, periodic_axes()))
                bad("IO-6: moving bodies " + std::to_string(moving[i].body) + " and " + std::to_string(moving[j].body) + " are closer than 2 cells at their initial positions (a cell must lie between them)");
}

std::vector<std::uint8_t> Simulation::Impl::raster_moving_full(const MovingBody& b) const {
    const std::array<std::uint32_t, 3>& S = opt.shape;
    const std::array<bool, 3> per = periodic_axes();
    const geo::ShapePtr pose = posed_shape(b, 0.0);
    const double tol = 1e-6 * b.scale;
    std::vector<std::uint8_t> mask(static_cast<std::size_t>(S[0]) * S[1] * S[2], 0);
    int lo[3], hi[3];
    for (std::size_t a = 0; a < 3; ++a) {
        lo[a] = per[a] && S[a] > 1 ? -1 : 0;
        hi[a] = per[a] && S[a] > 1 ? 1 : 0;
    }
    for (std::uint32_t k = 0; k < S[2]; ++k)
        for (std::uint32_t j = 0; j < S[1]; ++j)
            for (std::uint32_t i = 0; i < S[0]; ++i) {
                const double c[3] = {static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)};
                bool in = false;
                for (int mz = lo[2]; mz <= hi[2] && !in; ++mz)
                    for (int my = lo[1]; my <= hi[1] && !in; ++my)
                        for (int mx = lo[0]; mx <= hi[0] && !in; ++mx) {
                            const double q[3] = {c[0] + mx * static_cast<double>(S[0]), c[1] + my * static_cast<double>(S[1]), c[2] + mz * static_cast<double>(S[2])};
                            in = pose->inside({q[0] * b.scale, q[1] * b.scale, q[2] * b.scale}, tol);
                        }
                if (in) mask[i + static_cast<std::size_t>(S[0]) * (j + static_cast<std::size_t>(S[1]) * k)] = 1;
            }
    return mask;
}

void Simulation::Impl::moving_lists(const std::vector<std::uint8_t>& kind, turbolbm::sim::api::Engine& eng) {
    if (moving.empty()) return;
    const std::array<std::uint32_t, 3>& S = opt.shape;
    const std::uint64_t N = static_cast<std::uint64_t>(S[0]) * S[1] * S[2];
    std::vector<std::pair<std::uint64_t, std::uint32_t>> edge, all;
    for (const MovingBody& b : moving)
        for (const std::uint64_t n : b.cells) {
            all.emplace_back(n, b.slot);
            const std::int64_t c[3] = {static_cast<std::int64_t>(n % S[0]), static_cast<std::int64_t>((n / S[0]) % S[1]), static_cast<std::int64_t>(n / (static_cast<std::uint64_t>(S[0]) * S[1]))};
            bool listed = false;
            for (int k = 1; k < lat->q && !listed; ++k) {
                std::uint64_t m = 0, stride = 1;
                for (std::size_t a = 0; a < 3; ++a) {
                    const std::int64_t g = S[a];
                    const std::int64_t p = ((c[a] + lat->c[static_cast<std::size_t>(k)][a]) % g + g) % g;
                    m += static_cast<std::uint64_t>(p) * stride;
                    stride *= static_cast<std::uint64_t>(S[a]);
                }
                if (m < N && kind[m] == 0) listed = true;
            }
            if (listed) edge.emplace_back(n, b.slot);
        }
    const auto emit = [&](const char* field, std::vector<std::pair<std::uint64_t, std::uint32_t>>& v) {
        std::sort(v.begin(), v.end());
        std::vector<std::uint64_t> cells;
        std::vector<std::byte> payload(v.size() * 4);
        for (std::size_t i = 0; i < v.size(); ++i) {
            cells.push_back(v[i].first);
            std::memcpy(payload.data() + i * 4, &v[i].second, 4);
        }
        eng.set_sparse_list(field, std::move(cells), std::move(payload));
    };
    emit("body_cells", edge);
    if (eng.registry().find("body_id") != nullptr) emit("body_id", all);
    set_wall_tables(0, 1, &eng);
}

std::uint64_t Simulation::Impl::plan_motion(std::uint64_t t0, std::uint64_t n) {
    chunk_t0 = t0;
    std::uint64_t cut = n;
    for (MovingBody& b : moving) {
        b.cX.clear();
        b.cth.clear();
        b.cX.push_back(eval_X(b.motion, static_cast<double>(t0)));
        b.cth.push_back(eval_theta(b.motion, static_cast<double>(t0)));
        const double limit = 1.0 - b.motion.threshold;
        for (std::uint64_t s = t0; s < t0 + cut; ++s) {
            b.cX.push_back(eval_X(b.motion, static_cast<double>(s + 1)));
            b.cth.push_back(eval_theta(b.motion, static_cast<double>(s + 1)));
            const std::size_t i = static_cast<std::size_t>(s - t0);
            const Vec3& X1 = b.cX[i + 1];
            const double th1 = b.cth[i + 1];
            if (!(std::isfinite(X1[0]) && std::isfinite(X1[1]) && std::isfinite(X1[2]) && std::isfinite(th1)))
                bad("IO-6: the motion of body " + std::to_string(b.body) + " is not finite at step " + std::to_string(s + 1));
            const double sj = norm3(X1, b.cX[i]) + std::fabs(th1 - b.cth[i]) * b.r_max;
            if (sj > limit)
                throw Error(ErrorKind::Numerical, "IO-6: at step " + std::to_string(s) + " a point of moving body " + std::to_string(b.body) + " moves " + turbolbm::sim::g6(sj) + " cells in one step, above 1 - threshold = " + turbolbm::sim::g6(limit) +
                                                      ": the boundary would jump by more than one cell");
            if (sj > 0.2) {
                const std::string text = "IO-6: at step " + std::to_string(s) + " a point of moving body " + std::to_string(b.body) + " moves " + turbolbm::sim::g6(sj) + " cells in one step, above 0.2 (the flow may not stay finite)";
                if (opt.policy == "strict") throw Error(ErrorKind::Configuration, text);
                if (!jump_warned) {
                    turbolbm::sim::Warning w;
                    w.requirement = "IO-6";
                    w.subject = "jump";
                    w.text = text;
                    w.step = s;
                    own_warnings.push_back(std::move(w));
                    jump_warned = true;
                }
            }
            const double bound = norm3(X1, b.Xv) + std::fabs(th1 - b.thv) * b.r_max;
            if (bound > b.motion.threshold) {
                cut = s + 1 - t0;
                break;
            }
        }
    }
    return cut;
}

void Simulation::Impl::set_wall_tables(std::uint64_t t0, std::uint64_t n, turbolbm::sim::api::Engine* target) {
    turbolbm::sim::api::Engine& eng = target != nullptr ? *target : *engine;
    const std::array<std::uint32_t, 3>& S = opt.shape;
    const std::array<bool, 3> per = periodic_axes();
    const bool have = chunk_t0 == t0;
    for (MovingBody& b : moving) {
        if (!have || b.cX.size() < n + 1) {
            b.cX.clear();
            b.cth.clear();
            for (std::uint64_t i = 0; i <= n; ++i) {
                b.cX.push_back(eval_X(b.motion, static_cast<double>(t0 + i)));
                b.cth.push_back(eval_theta(b.motion, static_cast<double>(t0 + i)));
            }
        }
        std::vector<Vec3> hx(n + 2);
        std::vector<double> ht(n + 2);
        for (std::uint64_t i = 0; i < n + 2; ++i) {
            const double t = static_cast<double>(t0) + static_cast<double>(i) - 0.5;
            hx[i] = eval_X(b.motion, t);
            ht[i] = eval_theta(b.motion, t);
        }
        turbolbm::sim::ParamTable U, Om, R;
        for (std::uint64_t i = 0; i <= n; ++i) {
            const double t = static_cast<double>(t0 + i);
            U.times.push_back(t);
            U.values.push_back({hx[i + 1][0] - hx[i][0], hx[i + 1][1] - hx[i][1], hx[i + 1][2] - hx[i][2]});
            Om.times.push_back(t);
            std::vector<double> om{0.0, 0.0, 0.0};
            om[static_cast<std::size_t>(b.motion.axis)] = ht[i + 1] - ht[i];
            Om.values.push_back(std::move(om));
            R.times.push_back(t);
            std::vector<double> r(3);
            for (std::size_t a = 0; a < 3; ++a) {
                r[a] = b.motion.point[a] + b.cX[i][a];
                if (per[a]) r[a] = wrap_into(r[a], static_cast<double>(S[a]));
            }
            R.values.push_back(std::move(r));
        }
        const std::string k = "body" + std::to_string(b.slot) + "_";
        eng.set_parameter_table(k + "U", std::move(U));
        eng.set_parameter_table(k + "Omega", std::move(Om));
        eng.set_parameter_table(k + "R", std::move(R));
    }
    chunk_t0 = t0;
}

void Simulation::Impl::revoxelise(std::uint64_t t) {
    struct Timer {
        double& total;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { total += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
    } timer{body_move_seconds};
    const std::array<std::uint32_t, 3>& S = opt.shape;
    const std::array<bool, 3> per = periodic_axes();
    const std::uint64_t plane = static_cast<std::uint64_t>(S[0]) * S[1];
    const turbolbm::model::BitGroup* kg = engine->celltypes().find("kind");
    if (kg == nullptr) throw Error(ErrorKind::Internal, "IO-6: the model has no cell-type group `kind`");
    const std::uint32_t code_fluid = kg->code("fluid");
    const turbolbm::model::BitGroup* tk = engine->celltypes().find("thermal_kind");
    for (MovingBody& b : moving) {
        const std::uint32_t code_moving = kg->code("moving_wall") | (tk != nullptr ? tk->code(b.temperature ? "fixed" : "adiabatic") : 0u);
        const std::uint32_t code_fluid_t = code_fluid | (tk != nullptr ? tk->code("adiabatic") : 0u);
        const std::size_t idx = static_cast<std::size_t>(t - chunk_t0);
        const Vec3 X = b.cX.at(idx);
        const double th = b.cth.at(idx);
        const double bound = norm3(X, b.Xv) + std::fabs(th - b.thv) * b.r_max;
        if (!(bound > b.motion.threshold)) continue;

        const std::int64_t grow = static_cast<std::int64_t>(std::ceil(bound)) + 1;
        struct Range { std::int64_t start, count; };
        std::array<Range, 3> rg{};
        for (std::size_t a = 0; a < 3; ++a) {
            const std::int64_t g = S[a];
            if (b.cells.empty()) {
                rg[a] = {0, g};
                continue;
            }
            std::vector<std::int64_t> u;
            std::vector<std::uint8_t> occupied(static_cast<std::size_t>(g), 0);
            for (const std::uint64_t n : b.cells) occupied[static_cast<std::size_t>(a == 0 ? static_cast<std::int64_t>(n % S[0]) : a == 1 ? static_cast<std::int64_t>((n / S[0]) % S[1]) : static_cast<std::int64_t>(n / plane))] = 1;
            for (std::int64_t i = 0; i < g; ++i)
                if (occupied[static_cast<std::size_t>(i)] != 0) u.push_back(i);
            if (per[a]) {
                std::int64_t gap = u.front() + g - u.back(), start = u.front();
                for (std::size_t i = 1; i < u.size(); ++i)
                    if (u[i] - u[i - 1] > gap) {
                        gap = u[i] - u[i - 1];
                        start = u[i];
                    }
                const std::int64_t len = g - gap + 1 + 2 * grow;
                rg[a] = len >= g ? Range{0, g} : Range{start - grow, len};
            } else {
                rg[a] = {u.front() - grow, u.back() - u.front() + 1 + 2 * grow};
            }
        }

        const geo::ShapePtr pose = geo::posed(b.declared, {b.motion.point[0] * b.scale, b.motion.point[1] * b.scale, b.motion.point[2] * b.scale}, b.motion.axis, th, {X[0] * b.scale, X[1] * b.scale, X[2] * b.scale});
        const double tol = 1e-6 * b.scale;
        Vec3 est{};
        for (std::size_t a = 0; a < 3; ++a) est[a] = b.ctr[a] + (X[a] - b.Xv[a]);
        std::vector<std::uint64_t> next;
        for (std::int64_t k = rg[2].start; k < rg[2].start + rg[2].count; ++k)
            for (std::int64_t j = rg[1].start; j < rg[1].start + rg[1].count; ++j)
                for (std::int64_t i = rg[0].start; i < rg[0].start + rg[0].count; ++i) {
                    const std::int64_t raw[3] = {i, j, k};
                    std::int64_t cell[3];
                    Vec3 q{};
                    bool outside = false;
                    for (std::size_t a = 0; a < 3; ++a) {
                        const std::int64_t g = S[a];
                        if (per[a]) {
                            cell[a] = ((raw[a] % g) + g) % g;
                            const double d = static_cast<double>(cell[a]) - est[a];
                            q[a] = est[a] + (d - static_cast<double>(g) * std::round(d / static_cast<double>(g)));
                        } else {
                            cell[a] = raw[a];
                            q[a] = static_cast<double>(raw[a]);
                            if (raw[a] < 0 || raw[a] >= g) outside = true;
                        }
                    }
                    if (!pose->inside({q[0] * b.scale, q[1] * b.scale, q[2] * b.scale}, tol)) continue;
                    bool layer = outside;
                    for (std::size_t a = 0; a < 3 && !layer; ++a) layer = !per[a] && (cell[a] == 0 || cell[a] == static_cast<std::int64_t>(S[a]) - 1);
                    if (layer)
                        throw Error(ErrorKind::Numerical, "IO-6: at step " + std::to_string(t) + " moving body " + std::to_string(b.body) + " reaches the cell (" + std::to_string(raw[0]) + ", " + std::to_string(raw[1]) + ", " + std::to_string(raw[2]) +
                                                              "), which is outside the grid or in the boundary layer of a non-periodic face");
                    next.push_back(static_cast<std::uint64_t>(cell[0]) + S[0] * (static_cast<std::uint64_t>(cell[1]) + static_cast<std::uint64_t>(S[1]) * static_cast<std::uint64_t>(cell[2])));
                }
        std::sort(next.begin(), next.end());
        next.erase(std::unique(next.begin(), next.end()), next.end());
        for (const MovingBody& o : moving)
            if (&o != &b && within_two(next, o.cells, S, per))
                throw Error(ErrorKind::Numerical, "IO-6: at step " + std::to_string(t) + " moving body " + std::to_string(b.body) + " comes closer than 2 cells to moving body " + std::to_string(o.body));

        std::vector<std::uint64_t> covered, uncovered;
        std::set_difference(next.begin(), next.end(), b.cells.begin(), b.cells.end(), std::back_inserter(covered));
        std::set_difference(b.cells.begin(), b.cells.end(), next.begin(), next.end(), std::back_inserter(uncovered));
        std::vector<std::pair<std::uint64_t, std::uint32_t>> changes;
        for (const std::uint64_t c : covered) changes.emplace_back(c, code_moving);
        for (const std::uint64_t c : uncovered) changes.emplace_back(c, code_fluid_t);
        std::sort(changes.begin(), changes.end());
        if (!next.empty()) {
            Vec3 sum{};
            for (const std::uint64_t n : next) {
                const double c[3] = {static_cast<double>(n % S[0]), static_cast<double>((n / S[0]) % S[1]), static_cast<double>(n / plane)};
                for (std::size_t a = 0; a < 3; ++a) {
                    if (per[a]) {
                        const double g = static_cast<double>(S[a]), d = c[a] - est[a];
                        sum[a] += est[a] + (d - g * std::round(d / g));
                    } else {
                        sum[a] += c[a];
                    }
                }
            }
            for (std::size_t a = 0; a < 3; ++a) est[a] = sum[a] / static_cast<double>(next.size());
        }
        if (!changes.empty()) {
            std::vector<std::uint64_t> cells;
            std::vector<std::uint32_t> words;
            cells.reserve(changes.size());
            words.reserve(changes.size());
            for (const auto& c : changes) {
                cells.push_back(c.first);
                words.push_back(c.second);
            }
            try {
                auto prepared = engine->prepare_move(b.slot, cells, words);
                engine->commit_move(std::move(prepared));
            ++body_moves;
            } catch (const Error& e) {
                throw Error(e.kind(), std::string("step ") + std::to_string(t) + ", moving body " + std::to_string(b.body) + ": " + e.what());
            }
        }

        b.ctr = est;
        b.cells = std::move(next);
        b.Xv = X;
        b.thv = th;
        b.tv = t;
        {
            Vec3 Rv = b.ctr;
            for (std::size_t a = 0; a < 3; ++a) {
                Rv[a] = std::round(Rv[a]);
                if (per[a]) Rv[a] -= static_cast<double>(S[a]) * std::floor(Rv[a] / static_cast<double>(S[a]));
            }
            bodies[b.body - 1].R = Rv;
            for (const DiagDecl& d : diags)
                if (d.body == b.body && d.series != npos) engine->set_force_point(d.series, 0, Rv);
        }
    }
    const std::uint64_t total = empty_total();
    if (total > empty_logged) {
        turbolbm::sim::Warning w;
        w.requirement = "IO-6";
        w.subject = "empty activation";
        w.text = "IO-6 (b): at step " + std::to_string(t) + " " + std::to_string(total - empty_logged) + " uncovered cell(s) had an empty set of qualifying neighbours (activation density 1); " + std::to_string(total) + " in this run so far";
        w.step = t;
        own_warnings.push_back(std::move(w));
        empty_logged = total;
    }
}

geo::ShapePtr Simulation::Impl::posed_shape(const MovingBody& b, double t) const {
    const Vec3 X = eval_X(b.motion, t);
    const double sc = b.scale;
    return geo::posed(b.declared, {b.motion.point[0] * sc, b.motion.point[1] * sc, b.motion.point[2] * sc}, b.motion.axis, eval_theta(b.motion, t), {X[0] * sc, X[1] * sc, X[2] * sc});
}

std::uint64_t Simulation::Impl::empty_total() const { return empty_base + (engine ? engine->empty_activation_count() : 0); }

std::array<double, 3> Simulation::Impl::shifted_torque(const MovingBody& b, const turbolbm::sim::ForceResult& r) const {
    const Vec3 X = eval_X(b.motion, static_cast<double>(r.step > 0 ? r.step - 1 : 0));
    const Vec3 R0 = r.point;
    Vec3 d{R0[0] - (b.motion.point[0] + X[0]), R0[1] - (b.motion.point[1] + X[1]), R0[2] - (b.motion.point[2] + X[2])};
    const std::array<bool, 3> per = periodic_axes();
    for (std::size_t a = 0; a < 3; ++a)
        if (per[a]) {
            const double g = static_cast<double>(opt.shape[a]);
            d[a] -= g * std::round(d[a] / g);
        }
    const Vec3& F = r.force;
    return {r.torque[0] + (d[1] * F[2] - d[2] * F[1]), r.torque[1] + (d[2] * F[0] - d[0] * F[2]), r.torque[2] + (d[0] * F[1] - d[1] * F[0])};
}

turbolbm::sim::ForceBody Simulation::Impl::force_body_of(const BodyInfo& info) const {
    turbolbm::sim::ForceBody fb;
    if (info.slot != 0) fb.id = info.slot;
    else fb.user = info.user;
    fb.R = info.R;
    return fb;
}

}
