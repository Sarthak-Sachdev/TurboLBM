#include "sim/geometry/mesh/mesh.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <new>
#include <string>
#include <string_view>
#include <system_error>

#include "base/error.hpp"
#include "base/util.hpp"

namespace turbolbm::sim::mesh {

namespace {

[[noreturn]] void fail(ErrorKind kind, const std::string& what) { throw Error(kind, "IO-4: " + what); }

std::string lower_ext(const std::filesystem::path& p) {
    std::string e = utf8(p.extension());
    for (char& c : e) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return e;
}

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v'; }

std::vector<std::string_view> tokens(std::string_view line) {
    std::vector<std::string_view> t;
    std::size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && is_space(line[i])) ++i;
        const std::size_t b = i;
        while (i < line.size() && !is_space(line[i])) ++i;
        if (i > b) t.push_back(line.substr(b, i - b));
    }
    return t;
}

bool parse_double(std::string_view t, double& out) {
    if (!t.empty() && t.front() == '+') t.remove_prefix(1);
    if (t.empty()) return false;
    const auto r = std::from_chars(t.data(), t.data() + t.size(), out);
    return r.ec == std::errc() && r.ptr == t.data() + t.size() && std::isfinite(out);
}

bool parse_int(std::string_view t, long long& out) {
    if (!t.empty() && t.front() == '+') t.remove_prefix(1);
    if (t.empty()) return false;
    const auto r = std::from_chars(t.data(), t.data() + t.size(), out);
    return r.ec == std::errc() && r.ptr == t.data() + t.size();
}

std::string printable(std::string_view t) {
    std::string s;
    for (char c : t) {
        const unsigned char u = static_cast<unsigned char>(c);
        s.push_back(u >= 0x20 && u <= 0x7E ? c : '?');
        if (s.size() >= 40) break;
    }
    return s;
}

bool is_key(std::string_view line, char k) { return line.size() >= 2 && line[0] == k && (line[1] == ' ' || line[1] == '	'); }

struct Lines {
    std::string_view text;
    std::size_t pos = 0;
    std::size_t no = 0;
    bool next(std::string_view& line) {
        if (pos >= text.size()) return false;
        std::size_t e = text.find('\n', pos);
        if (e == std::string_view::npos) e = text.size();
        line = text.substr(pos, e - pos);
        pos = e + 1;
        ++no;
        return true;
    }
};

struct Builder {
    Mesh mesh;
    std::map<std::array<double, 3>, std::uint32_t> id;
    std::uint32_t vertex(const std::array<double, 3>& p) {
        const auto it = id.find(p);
        if (it != id.end()) return it->second;
        const auto n = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back(p);
        id.emplace(p, n);
        return n;
    }
};

Mesh read_binary_stl(const std::string& bytes, const std::string& name) {
    std::uint32_t n = 0;
    std::memcpy(&n, bytes.data() + 80, 4);
    Builder b;
    b.mesh.triangles.reserve(n);
    for (std::uint32_t t = 0; t < n; ++t) {
        const char* rec = bytes.data() + 84 + 50 * static_cast<std::size_t>(t);
        float f[12];
        std::memcpy(f, rec, 48);
        std::array<std::uint32_t, 3> tri{};
        for (int v = 0; v < 3; ++v) {
            std::array<double, 3> p{};
            for (int c = 0; c < 3; ++c) {
                const float x = f[3 + 3 * v + c];
                if (!std::isfinite(x)) fail(ErrorKind::InvalidArgument, name + ": facet " + std::to_string(t + 1) + " has a non-finite coordinate");
                p[static_cast<std::size_t>(c)] = static_cast<double>(x);
            }
            tri[static_cast<std::size_t>(v)] = b.vertex(p);
        }
        b.mesh.triangles.push_back(tri);
    }
    return std::move(b.mesh);
}

Mesh read_ascii_stl(const std::string& bytes, const std::string& name) {
    Lines lines{bytes};
    Builder b;
    std::string_view line;
    auto err = [&](const std::string& what) { fail(ErrorKind::InvalidArgument, name + ": line " + std::to_string(lines.no) + ": " + what); };
    auto next = [&](std::vector<std::string_view>& t) {
        while (lines.next(line)) {
            t = tokens(line);
            if (!t.empty()) return true;
        }
        return false;
    };
    auto need = [&](std::vector<std::string_view>& t, const char* what) {
        if (!next(t)) fail(ErrorKind::Io, name + ": unexpected end of file, expected " + what);
    };
    std::vector<std::string_view> t;
    if (!next(t) || t[0] != "solid") err("an ASCII STL starts with 'solid'");
    bool closed = false;
    while (next(t)) {
        closed = t[0] == "endsolid";
        if (closed || t[0] == "solid") continue;
        if (t[0] != "facet") err("expected 'facet', found '" + printable(t[0]) + "'");
        need(t, "'outer loop'");
        if (t.size() < 2 || t[0] != "outer" || t[1] != "loop") err("expected 'outer loop'");
        std::array<std::uint32_t, 3> tri{};
        for (int v = 0; v < 3; ++v) {
            need(t, "'vertex'");
            if (t[0] != "vertex" || t.size() < 4) err("expected 'vertex x y z'");
            std::array<double, 3> p{};
            for (std::size_t c = 0; c < 3; ++c)
                if (!parse_double(t[1 + c], p[c])) err("unreadable number '" + printable(t[1 + c]) + "'");
            tri[static_cast<std::size_t>(v)] = b.vertex(p);
        }
        need(t, "'endloop'");
        if (t[0] != "endloop") err("expected 'endloop'");
        need(t, "'endfacet'");
        if (t[0] != "endfacet") err("expected 'endfacet'");
        b.mesh.triangles.push_back(tri);
    }
    if (!closed) fail(ErrorKind::Io, name + ": unexpected end of file, expected 'endsolid'");
    return std::move(b.mesh);
}

Mesh read_stl(const std::string& bytes, const std::string& name) {
    const bool solid = bytes.compare(0, 5, "solid") == 0;
    if (bytes.size() >= 84) {
        std::uint32_t n = 0;
        std::memcpy(&n, bytes.data() + 80, 4);
        if (bytes.size() == 84 + 50 * static_cast<std::uint64_t>(n)) return read_binary_stl(bytes, name);
    }
    if (solid) return read_ascii_stl(bytes, name);
    if (bytes.size() < 84) fail(ErrorKind::Io, name + ": not an STL file (shorter than the 84 byte binary header and not ASCII)");
    fail(ErrorKind::Io, name + ": truncated or damaged binary STL (size " + std::to_string(bytes.size()) + " does not match its triangle count)");
}

Mesh read_obj(const std::string& bytes, const std::string& name) {
    Lines lines{bytes};
    Mesh m;
    std::string_view line;
    auto err = [&](const std::string& what) { fail(ErrorKind::InvalidArgument, name + ": line " + std::to_string(lines.no) + ": " + what); };
    while (lines.next(line)) {
        if (is_key(line, 'v')) {
            const auto t = tokens(line);
            if (t.size() < 4) err("a vertex needs three coordinates");
            std::array<double, 3> p{};
            for (std::size_t c = 0; c < 3; ++c)
                if (!parse_double(t[1 + c], p[c])) err("unreadable number '" + printable(t[1 + c]) + "'");
            m.vertices.push_back(p);
        } else if (is_key(line, 'f')) {
            const auto t = tokens(line);
            if (t.size() < 4) err("a face needs at least three vertices");
            std::vector<std::uint32_t> idx;
            const long long nv = static_cast<long long>(m.vertices.size());
            for (std::size_t c = 1; c < t.size(); ++c) {
                const std::string_view ref = t[c].substr(0, t[c].find('/'));
                long long v = 0;
                if (!parse_int(ref, v)) err("unreadable vertex index '" + printable(t[c]) + "'");
                if (v == 0) err("vertex index 0");
                const long long abs_index = v > 0 ? v : nv + v + 1;
                if (abs_index < 1 || abs_index > nv) err("vertex index " + std::to_string(v) + " is outside the " + std::to_string(nv) + " vertices read so far");
                idx.push_back(static_cast<std::uint32_t>(abs_index - 1));
            }
            for (std::size_t c = 1; c + 1 < idx.size(); ++c) m.triangles.push_back({idx[0], idx[c], idx[c + 1]});
        }
    }
    return m;
}

void require_finite(double x, const char* what) {
    if (!std::isfinite(x)) fail(ErrorKind::InvalidArgument, std::string(what) + " is not finite");
}

}

Mesh read(const std::filesystem::path& path) {
    const std::string name = utf8(path);
    const std::string ext = lower_ext(path);
    if (ext != ".stl" && ext != ".obj") fail(ErrorKind::InvalidArgument, name + ": unknown extension '" + printable(ext) + "' (expected .stl or .obj)");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) fail(ErrorKind::Io, name + ": cannot open the file");
    std::ifstream f(path, std::ios::binary);
    if (!f) fail(ErrorKind::Io, name + ": cannot open the file");
    std::string bytes;
    try {
        bytes.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    } catch (const std::bad_alloc&) {
        fail(ErrorKind::Io, name + ": out of memory while reading");
    }
    if (f.bad()) fail(ErrorKind::Io, name + ": read error");
    try {
        return ext == ".stl" ? read_stl(bytes, name) : read_obj(bytes, name);
    } catch (const std::bad_alloc&) {
        fail(ErrorKind::Io, name + ": out of memory while reading");
    }
}

Box3 bounds(const Mesh& m) {
    Box3 b{{0, 0, 0}, {0, 0, 0}};
    if (m.vertices.empty()) return b;
    b.lo = b.hi = m.vertices[0];
    for (const auto& v : m.vertices)
        for (std::size_t a = 0; a < 3; ++a) {
            b.lo[a] = std::min(b.lo[a], v[a]);
            b.hi[a] = std::max(b.hi[a], v[a]);
        }
    return b;
}

void scale(Mesh& m, double factor) {
    require_finite(factor, "scale factor");
    for (auto& v : m.vertices)
        for (double& x : v) x *= factor;
}

void fit(Mesh& m, int axis, double extent) {
    if (axis < 0 || axis > 2) fail(ErrorKind::InvalidArgument, "fit: axis must be 0, 1 or 2");
    if (!(std::isfinite(extent) && extent > 0.0)) fail(ErrorKind::InvalidArgument, "fit: the extent must be finite and positive");
    const Box3 b = bounds(m);
    const double have = b.hi[static_cast<std::size_t>(axis)] - b.lo[static_cast<std::size_t>(axis)];
    if (!(have > 0.0)) fail(ErrorKind::InvalidArgument, "fit: the mesh has no extent along the axis");
    scale(m, extent / have);
}

void rotate(Mesh& m, std::array<double, 3> axis, double angle_rad) {
    for (double a : axis) require_finite(a, "rotation axis");
    require_finite(angle_rad, "rotation angle");
    const double len = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    if (!(len > 0.0) || !std::isfinite(len)) fail(ErrorKind::InvalidArgument, "rotate: the axis must not be zero");
    const double kx = axis[0] / len, ky = axis[1] / len, kz = axis[2] / len;
    const double c = std::cos(angle_rad), s = std::sin(angle_rad), w = 1.0 - c;
    const double R[3][3] = {{c + kx * kx * w, kx * ky * w - kz * s, kx * kz * w + ky * s},
                            {ky * kx * w + kz * s, c + ky * ky * w, ky * kz * w - kx * s},
                            {kz * kx * w - ky * s, kz * ky * w + kx * s, c + kz * kz * w}};
    const Box3 b = bounds(m);
    std::array<double, 3> ctr{};
    for (std::size_t a = 0; a < 3; ++a) ctr[a] = 0.5 * (b.lo[a] + b.hi[a]);
    for (auto& v : m.vertices) {
        const double d[3] = {v[0] - ctr[0], v[1] - ctr[1], v[2] - ctr[2]};
        for (std::size_t a = 0; a < 3; ++a) v[a] = ctr[a] + R[a][0] * d[0] + R[a][1] * d[1] + R[a][2] * d[2];
    }
}

void at(Mesh& m, std::array<double, 3> center) {
    for (double a : center) require_finite(a, "centre");
    const Box3 b = bounds(m);
    std::array<double, 3> shift{};
    for (std::size_t a = 0; a < 3; ++a) shift[a] = center[a] - 0.5 * (b.lo[a] + b.hi[a]);
    for (auto& v : m.vertices)
        for (std::size_t a = 0; a < 3; ++a) v[a] += shift[a];
}

}
