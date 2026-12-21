#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/geometry/mesh/mesh.hpp"
#include "sim/geometry/mesh/voxelise.hpp"

namespace turbolbm::sim::mesh::testutil {

using Vec3 = std::array<double, 3>;
using Tri = std::array<Vec3, 3>;
using Tris = std::vector<Tri>;
using Shape3 = std::array<std::uint32_t, 3>;

inline Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Vec3 add(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline Vec3 mul(const Vec3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 cross(const Vec3& a, const Vec3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }

inline std::size_t cell_index(const Shape3& s, std::uint32_t i, std::uint32_t j, std::uint32_t k) { return i + static_cast<std::size_t>(s[0]) * (j + static_cast<std::size_t>(s[1]) * k); }
inline std::size_t cell_count(const Shape3& s) { return static_cast<std::size_t>(s[0]) * s[1] * s[2]; }

inline Mesh to_mesh(const Tris& tris) {
    Mesh m;
    std::map<Vec3, std::uint32_t> id;
    for (const Tri& t : tris) {
        std::array<std::uint32_t, 3> f{};
        for (int c = 0; c < 3; ++c) {
            auto it = id.find(t[static_cast<std::size_t>(c)]);
            if (it == id.end()) {
                it = id.emplace(t[static_cast<std::size_t>(c)], static_cast<std::uint32_t>(m.vertices.size())).first;
                m.vertices.push_back(t[static_cast<std::size_t>(c)]);
            }
            f[static_cast<std::size_t>(c)] = it->second;
        }
        m.triangles.push_back(f);
    }
    return m;
}
inline Tris to_tris(const Mesh& m) {
    Tris out;
    for (const auto& f : m.triangles) out.push_back({m.vertices.at(f[0]), m.vertices.at(f[1]), m.vertices.at(f[2])});
    return out;
}

inline double signed_volume(const Tris& tris) {
    double v = 0.0;
    for (const Tri& t : tris) v += dot(t[0], cross(t[1], t[2])) / 6.0;
    return v;
}

inline Tris box_tris(const Vec3& lo, const Vec3& hi, unsigned diag_bits = 0) {
    Tris out;
    for (int f = 0; f < 6; ++f) {
        const int a = f / 2;
        const bool high = (f % 2) == 1;
        const int b = (a + 1) % 3;
        const int c = (a + 2) % 3;
        auto corner = [&](int u, int v) {
            Vec3 p{};
            p[static_cast<std::size_t>(a)] = high ? hi[static_cast<std::size_t>(a)] : lo[static_cast<std::size_t>(a)];
            p[static_cast<std::size_t>(b)] = u ? hi[static_cast<std::size_t>(b)] : lo[static_cast<std::size_t>(b)];
            p[static_cast<std::size_t>(c)] = v ? hi[static_cast<std::size_t>(c)] : lo[static_cast<std::size_t>(c)];
            return p;
        };
        std::array<Vec3, 4> q;
        if (high) q = {corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)};
        else q = {corner(0, 0), corner(0, 1), corner(1, 1), corner(1, 0)};
        if (((diag_bits >> f) & 1u) == 0) {
            out.push_back({q[0], q[1], q[2]});
            out.push_back({q[0], q[2], q[3]});
        } else {
            out.push_back({q[0], q[1], q[3]});
            out.push_back({q[1], q[2], q[3]});
        }
    }
    return out;
}

inline Tris tetra_tris(const std::array<Vec3, 4>& v) {
    Tris t = {Tri{v[1], v[2], v[3]}, Tri{v[0], v[3], v[2]}, Tri{v[0], v[1], v[3]}, Tri{v[0], v[2], v[1]}};
    if (signed_volume(t) < 0.0) for (Tri& x : t) std::swap(x[1], x[2]);
    return t;
}

inline Tris octahedron_tris(const Vec3& c, double r) {
    const Vec3 px = add(c, {r, 0, 0}), mx = add(c, {-r, 0, 0}), py = add(c, {0, r, 0}), my = add(c, {0, -r, 0}), pz = add(c, {0, 0, r}), mz = add(c, {0, 0, -r});
    Tris t;
    for (int sx = 0; sx < 2; ++sx)
        for (int sy = 0; sy < 2; ++sy)
            for (int sz = 0; sz < 2; ++sz) {
                Tri tr = {sx ? mx : px, sy ? my : py, sz ? mz : pz};
                if ((sx + sy + sz) % 2 == 1) std::swap(tr[1], tr[2]);
                t.push_back(tr);
            }
    return t;
}

inline Tris icosphere(const Vec3& centre, double radius, int subdiv) {
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<Vec3> v = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    for (Vec3& p : v) p = mul(p, 1.0 / norm(p));
    const int f[20][3] = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
                          {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    Tris tris;
    for (const auto& ff : f) tris.push_back({v[static_cast<std::size_t>(ff[0])], v[static_cast<std::size_t>(ff[1])], v[static_cast<std::size_t>(ff[2])]});
    for (int s = 0; s < subdiv; ++s) {
        Tris next;
        for (const Tri& tr : tris) {
            auto mid = [](const Vec3& a, const Vec3& b) { const Vec3 m = mul(add(a, b), 0.5); return mul(m, 1.0 / norm(m)); };
            const Vec3 ab = mid(tr[0], tr[1]), bc = mid(tr[1], tr[2]), ca = mid(tr[2], tr[0]);
            next.push_back({tr[0], ab, ca});
            next.push_back({tr[1], bc, ab});
            next.push_back({tr[2], ca, bc});
            next.push_back({ab, bc, ca});
        }
        tris = std::move(next);
    }
    if (signed_volume(tris) < 0.0) for (Tri& x : tris) std::swap(x[1], x[2]);
    for (Tri& x : tris)
        for (Vec3& p : x) p = add(centre, mul(p, radius));
    return tris;
}

inline Tri sheet(double z, bool up) {
    Tri t = {Vec3{-20, -20, z}, Vec3{40, -20, z}, Vec3{-20, 40, z}};
    if (!up) std::swap(t[1], t[2]);
    return t;
}
inline Tris square(double z, bool up, double lo, double hi, bool alt) {
    std::array<Vec3, 4> q = {Vec3{lo, lo, z}, Vec3{hi, lo, z}, Vec3{hi, hi, z}, Vec3{lo, hi, z}};
    if (!up) q = {q[0], q[3], q[2], q[1]};
    if (!alt) return {Tri{q[0], q[1], q[2]}, Tri{q[0], q[2], q[3]}};
    return {Tri{q[0], q[1], q[3]}, Tri{q[1], q[2], q[3]}};
}

inline std::vector<std::size_t> permutation(std::size_t n, std::uint32_t seed) {
    std::vector<std::size_t> p(n);
    for (std::size_t i = 0; i < n; ++i) p[i] = i;
    std::mt19937 g(seed);
    for (std::size_t i = n; i > 1; --i) std::swap(p[i - 1], p[g() % i]);
    return p;
}
inline Tris reordered(const Tris& tris, std::uint32_t seed, bool reverse = false) {
    Tris out(tris.size());
    const auto p = permutation(tris.size(), seed);
    std::mt19937 g(seed + 17u);
    for (std::size_t i = 0; i < tris.size(); ++i) {
        Tri t = tris[p[i]];
        const unsigned r = g() % 3u;
        Tri u;
        for (unsigned c = 0; c < 3; ++c) u[c] = t[(c + r) % 3];
        if (reverse) std::swap(u[1], u[2]);
        out[i] = u;
    }
    return out;
}
inline Mesh shuffled_indexed(const Mesh& m, std::uint32_t seed) {
    const auto pv = permutation(m.vertices.size(), seed);
    std::vector<std::uint32_t> where(m.vertices.size());
    Mesh out;
    out.vertices.resize(m.vertices.size());
    for (std::size_t n = 0; n < pv.size(); ++n) {
        out.vertices[n] = m.vertices[pv[n]];
        where[pv[n]] = static_cast<std::uint32_t>(n);
    }
    const auto pt = permutation(m.triangles.size(), seed + 5u);
    for (std::size_t i = 0; i < pt.size(); ++i) {
        const auto& f = m.triangles[pt[i]];
        out.triangles.push_back({where[f[0]], where[f[1]], where[f[2]]});
    }
    return out;
}

inline std::filesystem::path out_dir(const std::string& name) {
    const std::filesystem::path d = std::filesystem::path("test-output") / "mesh" / name;
    std::filesystem::create_directories(d);
    return d;
}

inline void write_bytes(const std::filesystem::path& p, const std::string& bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}
inline std::string binary_stl_bytes(const Tris& tris, const std::string& header80 = "binary STL written by the mesh tests") {
    std::string b(80, '\0');
    std::memcpy(b.data(), header80.data(), std::min<std::size_t>(80, header80.size()));
    const std::uint32_t n = static_cast<std::uint32_t>(tris.size());
    b.append(reinterpret_cast<const char*>(&n), 4);
    for (const Tri& t : tris) {
        Vec3 nn = cross(sub(t[1], t[0]), sub(t[2], t[0]));
        const double l = norm(nn);
        nn = l > 0.0 ? mul(nn, 1.0 / l) : Vec3{0, 0, 0};
        float rec[12];
        for (int c = 0; c < 3; ++c) rec[c] = static_cast<float>(nn[static_cast<std::size_t>(c)]);
        for (int v = 0; v < 3; ++v)
            for (int c = 0; c < 3; ++c) rec[3 + 3 * v + c] = static_cast<float>(t[static_cast<std::size_t>(v)][static_cast<std::size_t>(c)]);
        b.append(reinterpret_cast<const char*>(rec), 48);
        b.append(2, '\0');
    }
    return b;
}
inline void write_binary_stl(const std::filesystem::path& p, const Tris& tris, const std::string& header80 = "binary STL written by the mesh tests") {
    write_bytes(p, binary_stl_bytes(tris, header80));
}
inline std::string num17(double x) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", x);
    return buf;
}
inline std::string ascii_stl_text(const Tris& tris) {
    std::string s = "solid m3-4-test\n";
    for (const Tri& t : tris) {
        Vec3 nn = cross(sub(t[1], t[0]), sub(t[2], t[0]));
        const double l = norm(nn);
        nn = l > 0.0 ? mul(nn, 1.0 / l) : Vec3{0, 0, 0};
        s += "  facet normal " + num17(nn[0]) + " " + num17(nn[1]) + " " + num17(nn[2]) + "\n    outer loop\n";
        for (const Vec3& v : t) s += "      vertex " + num17(v[0]) + " " + num17(v[1]) + " " + num17(v[2]) + "\n";
        s += "    endloop\n  endfacet\n";
    }
    return s + "endsolid m3-4-test\n";
}
inline void write_ascii_stl(const std::filesystem::path& p, const Tris& tris) { write_bytes(p, ascii_stl_text(tris)); }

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
inline bool starts_with(const std::string& s, const std::string& prefix) { return s.rfind(prefix, 0) == 0; }
inline bool is_refusal(const Caught& c, const std::string& id = "IO-4") {
    return c.thrown && starts_with(c.message, id) && (c.kind == turbolbm::ErrorKind::Io || c.kind == turbolbm::ErrorKind::InvalidArgument);
}

inline double orient3d(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) { return dot(sub(b, a), cross(sub(c, a), sub(d, a))); }
inline int tetra_class(const Vec3& p, const std::array<Vec3, 4>& v) {
    const double D = orient3d(v[0], v[1], v[2], v[3]);
    const double d[4] = {orient3d(p, v[1], v[2], v[3]), orient3d(v[0], p, v[2], v[3]), orient3d(v[0], v[1], p, v[3]), orient3d(v[0], v[1], v[2], p)};
    bool zero = false;
    for (double x : d) {
        const double l = x / D;
        if (l < 0.0) return -1;
        if (l == 0.0) zero = true;
    }
    return zero ? 0 : 1;
}

inline double winding(const Vec3& p, const Tris& tris) {
    double sum = 0.0;
    for (const Tri& t : tris) {
        const Vec3 a = sub(t[0], p), b = sub(t[1], p), c = sub(t[2], p);
        const double la = norm(a), lb = norm(b), lc = norm(c);
        const double den = la * lb * lc + dot(a, b) * lc + dot(a, c) * lb + dot(b, c) * la;
        sum += 2.0 * std::atan2(dot(a, cross(b, c)), den);
    }
    return sum / (4.0 * std::acos(-1.0));
}
inline int winding_class(const Vec3& p, const Tris& tris) {
    const double w = winding(p, tris);
    if (std::abs(w - 1.0) < 1e-6) return 1;
    if (std::abs(w) < 1e-6) return -1;
    return 0;
}

inline bool on_surface(const Vec3& p, const Tris& tris) {
    for (const Tri& t : tris) {
        const Vec3 n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
        if (n[0] == 0.0 && n[1] == 0.0 && n[2] == 0.0) {
            const Vec3 d = sub(t[1], t[0]);
            Vec3 far = d;
            if (dot(sub(t[2], t[0]), sub(t[2], t[0])) > dot(far, far)) far = sub(t[2], t[0]);
            if (dot(far, far) == 0.0) { if (p == t[0]) return true; continue; }
            const Vec3 q = sub(p, t[0]);
            const Vec3 c = cross(far, q);
            if (c[0] != 0.0 || c[1] != 0.0 || c[2] != 0.0) continue;
            const double lo = std::min({0.0, dot(sub(t[1], t[0]), far), dot(sub(t[2], t[0]), far)});
            const double hi = std::max({0.0, dot(sub(t[1], t[0]), far), dot(sub(t[2], t[0]), far)});
            const double x = dot(q, far);
            if (x >= lo && x <= hi) return true;
            continue;
        }
        if (dot(n, sub(p, t[0])) != 0.0) continue;
        bool in = true;
        for (int e = 0; e < 3 && in; ++e) {
            const Vec3 a = t[static_cast<std::size_t>(e)], b = t[static_cast<std::size_t>((e + 1) % 3)];
            in = dot(cross(sub(b, a), sub(p, a)), n) >= 0.0;
        }
        if (in) return true;
    }
    return false;
}
inline int exact_class(const Vec3& p, const Tris& tris) { return on_surface(p, tris) ? 0 : winding_class(p, tris); }

struct Comparison {
    std::uint64_t mismatches = 0, ambiguous = 0, ambiguous_set = 0, inside = 0;
    std::array<std::uint32_t, 3> first_bad{};
};
template <class Pred>
Comparison compare_mask(const std::vector<std::uint8_t>& mask, const Shape3& s, Pred&& pred) {
    Comparison r;
    if (mask.size() != cell_count(s)) {
        r.mismatches = ~0ull;
        return r;
    }
    for (std::uint32_t k = 0; k < s[2]; ++k)
        for (std::uint32_t j = 0; j < s[1]; ++j)
            for (std::uint32_t i = 0; i < s[0]; ++i) {
                const int want = pred(i, j, k);
                const std::uint8_t have = mask[cell_index(s, i, j, k)];
                r.inside += have;
                if (want == 0) {
                    ++r.ambiguous;
                    r.ambiguous_set += have;
                } else if ((want > 0) != (have != 0)) {
                    if (r.mismatches == 0) r.first_bad = {i, j, k};
                    ++r.mismatches;
                }
            }
    return r;
}
inline std::uint64_t count_set(const std::vector<std::uint8_t>& m) {
    std::uint64_t n = 0;
    for (auto v : m) n += v != 0;
    return n;
}

inline std::vector<std::uint8_t> block_mask(const Shape3& s, std::array<int, 3> lo, std::array<int, 3> hi) {
    std::vector<std::uint8_t> m(cell_count(s), 0);
    for (int k = lo[2]; k <= hi[2]; ++k)
        for (int j = lo[1]; j <= hi[1]; ++j)
            for (int i = lo[0]; i <= hi[0]; ++i)
                if (i >= 0 && j >= 0 && k >= 0 && i < static_cast<int>(s[0]) && j < static_cast<int>(s[1]) && k < static_cast<int>(s[2])) m[cell_index(s, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), static_cast<std::uint32_t>(k))] = 1;
    return m;
}

inline VoxelOptions options(std::optional<int> axis = {}, bool repair = false, std::uint32_t threads = 0, std::optional<double> si_m = {}) {
    VoxelOptions o;
    o.axis = axis;
    o.repair = repair;
    o.threads = threads;
    o.si_m = si_m;
    return o;
}

}
