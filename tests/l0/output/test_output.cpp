#include <doctest/doctest.h>
#include <hdf5.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

#include "base/error.hpp"
#include "sim/io/output/series.hpp"
#include "sim/io/output/snapshot.hpp"
#include "sim/io/output/vtk_legacy.hpp"
#include "sim/io/output/vtkhdf.hpp"
#include "../../common/text_util.hpp"

namespace {

namespace fs = std::filesystem;
namespace out = turbolbm::sim::out;
using u32 = std::uint32_t;

using turbolbm::test::fresh_dir;

float rho_value(u32 n) { return float(n) * 0.5f + 0.25f - 7.0f; }
float u_value(u32 c, u32 n) { return float(100 * c + n) * 0.25f - 3.0f; }
std::uint8_t kind_value(u32 n) { return std::uint8_t((n * 7u) % 251u); }

out::Snapshot make_snapshot(std::array<u32, 3> g, bool with_kind = true, u32 ucomp = 3) {
    out::Snapshot s;
    s.step = 1234;
    s.grid = g;
    const u32 N = g[0] * g[1] * g[2];
    out::FieldSnapshot rho;
    rho.name = "rho";
    rho.components = 1;
    rho.si_dim = {-3, 1, 0};
    std::vector<float> r(N);
    for (u32 n = 0; n < N; ++n) r[n] = rho_value(n);
    rho.soa = std::move(r);
    s.fields.push_back(std::move(rho));
    out::FieldSnapshot u;
    u.name = "u";
    u.components = ucomp;
    u.si_dim = {1, 0, -1};
    std::vector<float> uv(ucomp * N);
    for (u32 c = 0; c < ucomp; ++c)
        for (u32 n = 0; n < N; ++n) uv[c * N + n] = u_value(c, n);
    u.soa = std::move(uv);
    s.fields.push_back(std::move(u));
    if (with_kind) {
        out::FieldSnapshot kind;
        kind.name = "kind";
        kind.components = 1;
        kind.si_dim = {0, 0, 0};
        std::vector<std::uint8_t> k(N);
        for (u32 n = 0; n < N; ++n) k[n] = kind_value(n);
        kind.soa = std::move(k);
        s.fields.push_back(std::move(kind));
    }
    return s;
}

const out::FieldSnapshot& field(const out::Snapshot& s, const std::string& name) {
    for (const auto& f : s.fields)
        if (f.name == name) return f;
    FAIL("no field " << name);
    return s.fields.front();
}

double value_at(const out::FieldSnapshot& f, std::size_t idx) {
    if (const auto* v = std::get_if<std::vector<float>>(&f.soa)) return double((*v)[idx]);
    return double(std::get<std::vector<std::uint8_t>>(f.soa)[idx]);
}

std::size_t count_of(const out::FieldSnapshot& f) {
    if (const auto* v = std::get_if<std::vector<float>>(&f.soa)) return v->size();
    return std::get<std::vector<std::uint8_t>>(f.soa).size();
}

bool same_bits(float a, float b) { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); }

double si_factor(const std::array<int, 3>& d, const std::array<double, 3>& u) {
    return std::pow(u[0], d[0]) * std::pow(u[1], d[1]) * std::pow(u[2], d[2]);
}

bool near_rel(double a, double b, double rel) { return std::abs(a - b) <= rel * std::max(std::abs(a), std::abs(b)); }

struct Id {
    hid_t v;
    herr_t (*close)(hid_t);
    Id(hid_t id, herr_t (*c)(hid_t)) : v(id), close(c) {}
    Id(const Id&) = delete;
    Id& operator=(const Id&) = delete;
    ~Id() {
        if (v >= 0) close(v);
    }
};

template <class T>
std::vector<T> read_attr(hid_t obj, const char* name, hid_t mem, H5T_class_t cls, std::size_t size, bool is_signed, std::size_t n) {
    INFO("attribute " << name);
    REQUIRE(H5Aexists(obj, name) > 0);
    Id a(H5Aopen(obj, name, H5P_DEFAULT), H5Aclose);
    REQUIRE(a.v >= 0);
    Id t(H5Aget_type(a.v), H5Tclose);
    CHECK(H5Tget_class(t.v) == cls);
    if (size != 0) CHECK(H5Tget_size(t.v) == size);
    if (cls == H5T_INTEGER) CHECK((H5Tget_sign(t.v) == H5T_SGN_2) == is_signed);
    Id sp(H5Aget_space(a.v), H5Sclose);
    REQUIRE(H5Sget_simple_extent_npoints(sp.v) == hssize_t(n));
    std::vector<T> r(n);
    REQUIRE(H5Aread(a.v, mem, r.data()) >= 0);
    return r;
}

struct Dataset {
    std::vector<hsize_t> dims;
    std::vector<float> f32;
    std::vector<std::uint8_t> u8;
    std::array<std::int32_t, 3> si_dim{};
};

Dataset read_dataset(hid_t file, const std::string& name, bool is_float) {
    INFO("dataset " << name);
    const std::string path = "/VTKHDF/PointData/" + name;
    REQUIRE(H5Lexists(file, path.c_str(), H5P_DEFAULT) > 0);
    Id d(H5Dopen2(file, path.c_str(), H5P_DEFAULT), H5Dclose);
    REQUIRE(d.v >= 0);
    Id t(H5Dget_type(d.v), H5Tclose);
    if (is_float) {
        CHECK(H5Tget_class(t.v) == H5T_FLOAT);
        CHECK(H5Tget_size(t.v) == 4);
    } else {
        CHECK(H5Tget_class(t.v) == H5T_INTEGER);
        CHECK(H5Tget_size(t.v) == 1);
        CHECK(H5Tget_sign(t.v) == H5T_SGN_NONE);
    }
    Id sp(H5Dget_space(d.v), H5Sclose);
    const int rank = H5Sget_simple_extent_ndims(sp.v);
    REQUIRE(rank > 0);
    Dataset r;
    r.dims.resize(std::size_t(rank));
    H5Sget_simple_extent_dims(sp.v, r.dims.data(), nullptr);
    hsize_t total = 1;
    for (hsize_t x : r.dims) total *= x;
    if (is_float) {
        r.f32.resize(total);
        REQUIRE(H5Dread(d.v, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, r.f32.data()) >= 0);
    } else {
        r.u8.resize(total);
        REQUIRE(H5Dread(d.v, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT, r.u8.data()) >= 0);
    }
    const auto sd = read_attr<std::int32_t>(d.v, "turbolbm_si_dim", H5T_NATIVE_INT32, H5T_INTEGER, 4, true, 3);
    for (int i = 0; i < 3; ++i) r.si_dim[std::size_t(i)] = sd[std::size_t(i)];
    return r;
}

void verify_vtkhdf(const fs::path& path, const out::Snapshot& s, bool si) {
    CHECK_FALSE(fs::exists(fs::path(path) += ".tmp"));
    const auto u8 = path.u8string();
    const std::string utf8(u8.begin(), u8.end());
    Id file(H5Fopen(utf8.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    REQUIRE(file.v >= 0);
    REQUIRE(H5Lexists(file.v, "/VTKHDF", H5P_DEFAULT) > 0);
    Id root(H5Gopen2(file.v, "/VTKHDF", H5P_DEFAULT), H5Gclose);
    REQUIRE(root.v >= 0);

    const auto version = read_attr<std::int64_t>(root.v, "Version", H5T_NATIVE_INT64, H5T_INTEGER, 0, true, 2);
    CHECK(version[0] == 2);
    CHECK(version[1] == 1);

    {
        REQUIRE(H5Aexists(root.v, "Type") > 0);
        Id a(H5Aopen(root.v, "Type", H5P_DEFAULT), H5Aclose);
        Id t(H5Aget_type(a.v), H5Tclose);
        CHECK(H5Tget_class(t.v) == H5T_STRING);
        CHECK(H5Tis_variable_str(t.v) == 0);
        CHECK(H5Tget_size(t.v) == 9);
        CHECK(H5Tget_cset(t.v) == H5T_CSET_ASCII);
        CHECK(H5Tget_strpad(t.v) != H5T_STR_NULLTERM);
        char buf[16] = {};
        REQUIRE(H5Aread(a.v, t.v, buf) >= 0);
        CHECK(std::string(buf, 9) == "ImageData");
    }

    const auto we = read_attr<std::int64_t>(root.v, "WholeExtent", H5T_NATIVE_INT64, H5T_INTEGER, 0, true, 6);
    const std::array<std::int64_t, 6> exp_we = {0, std::int64_t(s.grid[0]) - 1, 0, std::int64_t(s.grid[1]) - 1, 0, std::int64_t(s.grid[2]) - 1};
    for (std::size_t i = 0; i < 6; ++i) CHECK(we[i] == exp_we[i]);

    const std::array<double, 3> units = s.m_kg_s ? *s.m_kg_s : std::array<double, 3>{1.0, 1.0, 1.0};
    const auto origin = read_attr<double>(root.v, "Origin", H5T_NATIVE_DOUBLE, H5T_FLOAT, 8, false, 3);
    const auto spacing = read_attr<double>(root.v, "Spacing", H5T_NATIVE_DOUBLE, H5T_FLOAT, 8, false, 3);
    for (std::size_t a = 0; a < 3; ++a) {
        CHECK(origin[a] == double(s.origin_cell[a]) * units[0]);
        CHECK(spacing[a] == double(s.stride) * units[0]);
    }
    const auto direction = read_attr<double>(root.v, "Direction", H5T_NATIVE_DOUBLE, H5T_FLOAT, 8, false, 9);
    for (std::size_t i = 0; i < 9; ++i) CHECK(direction[i] == ((i % 4 == 0) ? 1.0 : 0.0));

    const auto step = read_attr<std::uint64_t>(root.v, "turbolbm_step", H5T_NATIVE_UINT64, H5T_INTEGER, 8, false, 1);
    CHECK(step[0] == s.step);
    const auto vt = read_attr<std::int64_t>(root.v, "turbolbm_valid_time", H5T_NATIVE_INT64, H5T_INTEGER, 8, true, 1);
    CHECK(vt[0] == (s.valid_time ? std::int64_t(*s.valid_time) : std::int64_t(-1)));
    const auto un = read_attr<double>(root.v, "turbolbm_units", H5T_NATIVE_DOUBLE, H5T_FLOAT, 8, false, 3);
    for (std::size_t a = 0; a < 3; ++a) CHECK(un[a] == units[a]);
    const auto sif = read_attr<std::uint8_t>(root.v, "turbolbm_si", H5T_NATIVE_UINT8, H5T_INTEGER, 1, false, 1);
    CHECK(sif[0] == (si ? 1 : 0));

    REQUIRE(H5Lexists(file.v, "/VTKHDF/PointData", H5P_DEFAULT) > 0);
    const std::size_t N = std::size_t(s.grid[0]) * s.grid[1] * s.grid[2];
    for (const auto& f : s.fields) {
        INFO("field " << f.name);
        const bool is_float = std::holds_alternative<std::vector<float>>(f.soa);
        const Dataset d = read_dataset(file.v, f.name, is_float);
        std::vector<hsize_t> shape = {s.grid[2], s.grid[1], s.grid[0]};
        if (s.grid[2] == 1) shape.erase(shape.begin());
        if (s.grid[2] == 1 && s.grid[1] == 1) shape.erase(shape.begin());
        if (f.components > 1) shape.push_back(f.components);
        CHECK(d.dims == shape);
        for (int a = 0; a < 3; ++a) CHECK(d.si_dim[std::size_t(a)] == f.si_dim[std::size_t(a)]);
        const std::size_t total = is_float ? d.f32.size() : d.u8.size();
        REQUIRE(total == N * f.components);
        REQUIRE(count_of(f) == total);
        std::size_t mismatches = 0;
        for (std::size_t n = 0; n < N; ++n)
            for (u32 c = 0; c < f.components; ++c) {
                const std::size_t src = c * N + n;
                const std::size_t dst = n * f.components + c;
                if (is_float) {
                    const float v = std::get<std::vector<float>>(f.soa)[src];
                    const float want = si ? float(double(v) * si_factor(f.si_dim, units)) : v;
                    if (!same_bits(d.f32[dst], want)) ++mismatches;
                } else {
                    if (d.u8[dst] != std::get<std::vector<std::uint8_t>>(f.soa)[src]) ++mismatches;
                }
            }
        CHECK(mismatches == 0);
    }
}

struct LegacyArray {
    std::string type;
    std::uint32_t ncomp = 0;
    std::vector<double> v;
};
struct LegacyFile {
    std::array<std::uint32_t, 3> dims{};
    std::array<double, 3> origin{}, spacing{};
    std::uint64_t npoints = 0;
    std::map<std::string, LegacyArray> arrays;
    bool ok = false;
};

LegacyFile read_legacy(const fs::path& path) {
    LegacyFile f;
    std::ifstream is(path, std::ios::binary);
    REQUIRE(is.good());
    const std::string bytes((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
    std::size_t pos = 0;
    auto next_line = [&]() {
        std::string line;
        while (pos < bytes.size() && bytes[pos] != '\n') line += bytes[pos++];
        if (pos < bytes.size()) ++pos;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return line;
    };
    const std::string l0 = next_line();
    REQUIRE(l0.rfind("# vtk DataFile Version", 0) == 0);
    next_line();
    REQUIRE(next_line() == "BINARY");
    REQUIRE(next_line() == "DATASET STRUCTURED_POINTS");
    while (pos < bytes.size()) {
        const std::string line = next_line();
        if (line.empty()) continue;
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        if (key == "DIMENSIONS") {
            ls >> f.dims[0] >> f.dims[1] >> f.dims[2];
        } else if (key == "ORIGIN") {
            ls >> f.origin[0] >> f.origin[1] >> f.origin[2];
        } else if (key == "SPACING") {
            ls >> f.spacing[0] >> f.spacing[1] >> f.spacing[2];
        } else if (key == "POINT_DATA") {
            ls >> f.npoints;
        } else if (key == "SCALARS" || key == "VECTORS") {
            LegacyArray a;
            std::string name;
            ls >> name >> a.type;
            if (key == "SCALARS") {
                a.ncomp = 1;
                ls >> a.ncomp;
                REQUIRE(next_line() == "LOOKUP_TABLE default");
            } else {
                a.ncomp = 3;
            }
            std::size_t width = 0;
            if (a.type == "float" || a.type == "int") width = 4;
            else if (a.type == "unsigned_char") width = 1;
            REQUIRE(width != 0);
            const std::size_t count = std::size_t(f.npoints) * a.ncomp;
            REQUIRE(pos + count * width <= bytes.size());
            a.v.resize(count);
            for (std::size_t i = 0; i < count; ++i) {
                const auto* p = reinterpret_cast<const unsigned char*>(bytes.data() + pos + i * width);
                if (a.type == "unsigned_char") {
                    a.v[i] = double(p[0]);
                } else {
                    const std::uint32_t be = (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | std::uint32_t(p[3]);
                    a.v[i] = (a.type == "float") ? double(std::bit_cast<float>(be)) : double(std::bit_cast<std::int32_t>(be));
                }
            }
            pos += count * width;
            f.arrays[name] = std::move(a);
        } else {
            FAIL("unexpected legacy VTK keyword: " << key);
        }
    }
    f.ok = true;
    return f;
}

void verify_legacy(const fs::path& path, const out::Snapshot& s, bool si) {
    const LegacyFile f = read_legacy(path);
    REQUIRE(f.ok);
    for (std::size_t a = 0; a < 3; ++a) CHECK(f.dims[a] == s.grid[a]);
    const std::array<double, 3> units = s.m_kg_s ? *s.m_kg_s : std::array<double, 3>{1.0, 1.0, 1.0};
    for (std::size_t a = 0; a < 3; ++a) {
        CHECK(near_rel(f.origin[a], double(s.origin_cell[a]) * units[0], 1e-9));
        CHECK(near_rel(f.spacing[a], double(s.stride) * units[0], 1e-9));
    }
    const std::size_t N = std::size_t(s.grid[0]) * s.grid[1] * s.grid[2];
    CHECK(f.npoints == N);
    CHECK(f.arrays.size() == s.fields.size());
    for (const auto& src : s.fields) {
        INFO("field " << src.name);
        REQUIRE(f.arrays.count(src.name) == 1);
        const LegacyArray& a = f.arrays.at(src.name);
        CHECK(a.ncomp == (src.components == 1 ? 1u : 3u));
        REQUIRE(a.v.size() == N * a.ncomp);
        const bool is_float = std::holds_alternative<std::vector<float>>(src.soa);
        std::size_t mismatches = 0;
        for (std::size_t n = 0; n < N; ++n)
            for (u32 c = 0; c < a.ncomp; ++c) {
                double want = 0.0;
                if (c < src.components) {
                    want = value_at(src, c * N + n);
                    if (si && is_float) want = double(float(want * si_factor(src.si_dim, units)));
                }
                if (a.v[n * a.ncomp + c] != want) ++mismatches;
            }
        CHECK(mismatches == 0);
    }
}

std::string slurp(const fs::path& p) {
    std::ifstream is(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
}

std::string file_name_for(const std::string& name, std::uint64_t step, const char* ext) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "_%010llu", static_cast<unsigned long long>(step));
    return name + buf + ext;
}

struct SeriesEntry {
    std::string name;
    double time;
};

std::vector<SeriesEntry> read_series(const fs::path& p) {
    const std::string text = slurp(p);
    CHECK(std::regex_search(text, std::regex("\"file-series-version\"\\s*:\\s*\"1\\.0\"")));
    std::vector<SeriesEntry> r;
    const std::regex re("\"name\"\\s*:\\s*\"([^\"]*)\"\\s*,\\s*\"time\"\\s*:\\s*([-+0-9.eE]+)");
    for (std::sregex_iterator it(text.begin(), text.end(), re), end; it != end; ++it) r.push_back({(*it)[1].str(), std::stod((*it)[2].str())});
    return r;
}

template <class F>
void expect_invalid_argument(F&& f, const char* what) {
    INFO(what);
    bool threw = false;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        threw = true;
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        CHECK(std::string(e.what()).rfind("IO-16:", 0) == 0);
    }
    CHECK(threw);
}

template <class F>
void expect_invalid_prefix(F&& f, const char* prefix, const char* what) {
    INFO(what);
    bool threw = false;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        threw = true;
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        CHECK(std::string(e.what()).rfind(prefix, 0) == 0);
    }
    CHECK(threw);
}

template <class F>
bool throws_only_io(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind() == turbolbm::ErrorKind::Io;
    } catch (...) {
        return false;
    }
    return false;
}

template <class F>
bool throws_io(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind() == turbolbm::ErrorKind::Io;
    }
    return false;
}

}

TEST_CASE("VTKHDF layout") {
    const fs::path dir = fresh_dir("io15_vtkhdf_layout");
    SUBCASE("5x4x3 snapshot with rho, u and kind, no units, no valid time") {
        out::Snapshot s = make_snapshot({5, 4, 3});
        s.origin_cell = {2, 1, 0};
        const fs::path p = dir / "a.vtkhdf";
        out::write_vtkhdf(p, s);
        verify_vtkhdf(p, s, false);
        Id file(H5Fopen(p.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
        REQUIRE(file.v >= 0);
        const Dataset u = read_dataset(file.v, "u", true);
        REQUIRE(u.dims.size() == 4);
        const std::size_t at = ((std::size_t(2) * 4 + 3) * 5 + 4) * 3 + 1;
        REQUIRE(at < u.f32.size());
        CHECK(same_bits(u.f32[at], u_value(1, 59)));
        const Dataset rho = read_dataset(file.v, "rho", true);
        CHECK(rho.dims == std::vector<hsize_t>{3, 4, 5});
        CHECK(same_bits(rho.f32[1 + 5 * (2 + 4 * 1)], rho_value(1 + 5 * (2 + 4 * 1))));
    }
    SUBCASE("valid_time, step and a second grid shape") {
        out::Snapshot s = make_snapshot({3, 2, 4}, false);
        s.step = 9876543210ull;
        s.valid_time = 9876543200ull;
        const fs::path p = dir / "b.vtkhdf";
        out::write_vtkhdf(p, s);
        verify_vtkhdf(p, s, false);
    }
    SUBCASE("writing again replaces the file") {
        out::Snapshot s = make_snapshot({5, 4, 3});
        const fs::path p = dir / "c.vtkhdf";
        out::write_vtkhdf(p, s);
        out::Snapshot t = make_snapshot({2, 2, 2}, false);
        out::write_vtkhdf(p, t);
        verify_vtkhdf(p, t, false);
    }
}

TEST_CASE("box and stride") {
    out::Snapshot whole = make_snapshot({6, 5, 4});
    whole.valid_time = 77;
    whole.m_kg_s = std::array<double, 3>{0.5, 2.0, 0.25};
    const std::size_t NW = 6 * 5 * 4;
    auto whole_index = [](u32 i, u32 j, u32 k) { return std::size_t(i) + 6 * (std::size_t(j) + 5 * std::size_t(k)); };

    auto check_values = [&](const out::Snapshot& r, std::array<u32, 3> lo, u32 stride) {
        const std::size_t NR = std::size_t(r.grid[0]) * r.grid[1] * r.grid[2];
        std::size_t mismatches = 0;
        for (const auto& rf : r.fields) {
            const auto& wf = field(whole, rf.name);
            CHECK(rf.components == wf.components);
            CHECK(rf.si_dim == wf.si_dim);
            CHECK(rf.soa.index() == wf.soa.index());
            REQUIRE(count_of(rf) == NR * rf.components);
            for (u32 c = 0; c < rf.components; ++c)
                for (u32 k = 0; k < r.grid[2]; ++k)
                    for (u32 j = 0; j < r.grid[1]; ++j)
                        for (u32 i = 0; i < r.grid[0]; ++i) {
                            const std::size_t dst = c * NR + i + std::size_t(r.grid[0]) * (j + std::size_t(r.grid[1]) * k);
                            const std::size_t src = c * NW + whole_index(lo[0] + stride * i, lo[1] + stride * j, lo[2] + stride * k);
                            if (value_at(rf, dst) != value_at(wf, src)) ++mismatches;
                        }
        }
        CHECK(mismatches == 0);
        CHECK(r.step == whole.step);
        CHECK(r.valid_time == whole.valid_time);
        CHECK(r.m_kg_s == whole.m_kg_s);
    };
    const std::vector<std::string> all;

    SUBCASE("lo (1,0,1), hi (5,4,3), stride 2 gives grid (2,2,1)") {
        const out::Snapshot r = out::restrict(whole, {1, 0, 1}, {5, 4, 3}, 2, all);
        CHECK(r.grid == std::array<u32, 3>{2, 2, 1});
        CHECK(r.origin_cell == std::array<u32, 3>{1, 0, 1});
        CHECK(r.stride == 2);
        CHECK(r.fields.size() == 3);
        check_values(r, {1, 0, 1}, 2);
        const auto& rho = std::get<std::vector<float>>(field(r, "rho").soa);
        CHECK(same_bits(rho[1 + 2 * 1], rho_value(3 + 6 * (2 + 5 * 1))));
    }
    SUBCASE("the upper bound is exclusive and the extent rounds up") {
        const out::Snapshot r = out::restrict(whole, {0, 0, 0}, {6, 5, 4}, 4, all);
        CHECK(r.grid == std::array<u32, 3>{2, 2, 1});
        CHECK(r.origin_cell == std::array<u32, 3>{0, 0, 0});
        CHECK(r.stride == 4);
        check_values(r, {0, 0, 0}, 4);
    }
    SUBCASE("the whole box with stride 1 reproduces the snapshot") {
        const out::Snapshot r = out::restrict(whole, {0, 0, 0}, {6, 5, 4}, 1, all);
        CHECK(r.grid == whole.grid);
        CHECK(r.stride == 1);
        check_values(r, {0, 0, 0}, 1);
    }
    SUBCASE("chosen fields only") {
        const std::vector<std::string> names = {"u"};
        const out::Snapshot r = out::restrict(whole, {1, 1, 1}, {4, 4, 3}, 1, names);
        REQUIRE(r.fields.size() == 1);
        CHECK(r.fields[0].name == "u");
        CHECK(r.fields[0].components == 3);
        CHECK(r.grid == std::array<u32, 3>{3, 3, 2});
        check_values(r, {1, 1, 1}, 1);
    }
    SUBCASE("a box outside the grid, an empty box and a zero stride are refused") {
        expect_invalid_argument([&] { out::restrict(whole, {0, 0, 0}, {7, 5, 4}, 1, all); }, "hi.x = 7 > 6");
        expect_invalid_argument([&] { out::restrict(whole, {0, 0, 0}, {6, 5, 5}, 1, all); }, "hi.z = 5 > 4");
        expect_invalid_argument([&] { out::restrict(whole, {2, 0, 0}, {2, 5, 4}, 1, all); }, "lo.x == hi.x");
        expect_invalid_argument([&] { out::restrict(whole, {3, 0, 0}, {2, 5, 4}, 1, all); }, "lo.x > hi.x");
        expect_invalid_argument([&] { out::restrict(whole, {0, 0, 0}, {6, 5, 4}, 0, all); }, "stride 0");
    }
}

TEST_CASE("SI") {
    const fs::path dir = fresh_dir("io16_si");
    out::Snapshot s = make_snapshot({5, 4, 3});
    s.origin_cell = {3, 0, 1};
    s.stride = 2;
    s.valid_time = 40;
    s.m_kg_s = std::array<double, 3>{0.01, 1e-3, 2e-4};
    const out::Snapshot before = s;
    const fs::path p = dir / "si.vtkhdf";
    out::write_vtkhdf(p, s);
    verify_vtkhdf(p, s, true);

    Id file(H5Fopen(p.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    REQUIRE(file.v >= 0);
    const Dataset u = read_dataset(file.v, "u", true);
    const auto& usrc = std::get<std::vector<float>>(field(s, "u").soa);
    std::size_t mismatches = 0;
    for (std::size_t n = 0; n < 60; ++n)
        for (std::size_t c = 0; c < 3; ++c) {
            const float want = float(double(usrc[c * 60 + n]) * 0.01 / 2e-4);
            if (!same_bits(u.f32[n * 3 + c], want)) ++mismatches;
        }
    CHECK(mismatches == 0);
    CHECK(u.f32[0] != usrc[0]);
    Id root(H5Gopen2(file.v, "/VTKHDF", H5P_DEFAULT), H5Gclose);
    const auto spacing = read_attr<double>(root.v, "Spacing", H5T_NATIVE_DOUBLE, H5T_FLOAT, 8, false, 3);
    CHECK(spacing[0] == 0.01 * 2);
    CHECK(spacing[1] == 0.01 * 2);
    CHECK(spacing[2] == 0.01 * 2);
    const auto origin = read_attr<double>(root.v, "Origin", H5T_NATIVE_DOUBLE, H5T_FLOAT, 8, false, 3);
    CHECK(origin[0] == 3 * 0.01);
    CHECK(origin[1] == 0.0);
    CHECK(origin[2] == 1 * 0.01);
    const auto si = read_attr<std::uint8_t>(root.v, "turbolbm_si", H5T_NATIVE_UINT8, H5T_INTEGER, 1, false, 1);
    CHECK(si[0] == 1);
    const auto vt = read_attr<std::int64_t>(root.v, "turbolbm_valid_time", H5T_NATIVE_INT64, H5T_INTEGER, 8, true, 1);
    CHECK(vt[0] == 40);

    CHECK(count_of(field(s, "u")) == count_of(field(before, "u")));
    bool unchanged = true;
    for (std::size_t i = 0; i < count_of(field(s, "u")); ++i) unchanged = unchanged && value_at(field(s, "u"), i) == value_at(field(before, "u"), i);
    CHECK(unchanged);

    out::Snapshot raw = s;
    raw.m_kg_s.reset();
    const fs::path q = dir / "raw.vtkhdf";
    out::write_vtkhdf(q, raw);
    verify_vtkhdf(q, raw, false);
}

TEST_CASE("legacy") {
    const fs::path dir = fresh_dir("io15_legacy");
    SUBCASE("the snapshot of the layout test, no units") {
        out::Snapshot s = make_snapshot({5, 4, 3});
        s.origin_cell = {2, 1, 0};
        const fs::path p = dir / "a.vtk";
        out::write_vtk_legacy(p, s);
        verify_legacy(p, s, false);
    }
    SUBCASE("SI values, origin and spacing in metres") {
        out::Snapshot s = make_snapshot({5, 4, 3});
        s.origin_cell = {2, 1, 0};
        s.stride = 2;
        s.m_kg_s = std::array<double, 3>{0.01, 1e-3, 2e-4};
        const fs::path p = dir / "si.vtk";
        out::write_vtk_legacy(p, s);
        verify_legacy(p, s, true);
    }
    SUBCASE("a two-dimensional vector is padded with z = 0") {
        out::Snapshot s;
        s.step = 5;
        s.grid = {4, 3, 1};
        const std::size_t N = 12;
        out::FieldSnapshot p;
        p.name = "p";
        p.si_dim = {-1, 1, -2};
        std::vector<float> pv(N);
        for (u32 n = 0; n < N; ++n) pv[n] = rho_value(n);
        p.soa = std::move(pv);
        s.fields.push_back(std::move(p));
        out::FieldSnapshot uv;
        uv.name = "uv";
        uv.components = 2;
        uv.si_dim = {1, 0, -1};
        std::vector<float> v(2 * N);
        for (u32 c = 0; c < 2; ++c)
            for (u32 n = 0; n < N; ++n) v[c * N + n] = u_value(c, n);
        uv.soa = std::move(v);
        s.fields.push_back(std::move(uv));
        const fs::path path = dir / "d2.vtk";
        out::write_vtk_legacy(path, s);
        verify_legacy(path, s, false);
        const LegacyFile f = read_legacy(path);
        const LegacyArray& a = f.arrays.at("uv");
        REQUIRE(a.ncomp == 3);
        CHECK(a.v[5 * 3 + 0] == double(u_value(0, 5)));
        CHECK(a.v[5 * 3 + 1] == double(u_value(1, 5)));
        CHECK(a.v[5 * 3 + 2] == 0.0);
        CHECK(a.type == "float");
    }
}

TEST_CASE("series") {
    const fs::path base = fresh_dir("io15_series");

    SUBCASE("three writes give three files and a series file in step order") {
        const fs::path dir = base / "a";
        out::FieldOutput fo(dir, "run", true, false);
        const std::uint64_t steps[3] = {0, 100, 250};
        std::vector<out::Snapshot> snaps;
        for (int i = 0; i < 3; ++i) {
            out::Snapshot s = make_snapshot({3, 2, 2}, false);
            s.step = steps[i];
            snaps.push_back(s);
        }
        for (int i = 0; i < 3; ++i) {
            fo.write(snaps[std::size_t(i)]);
            const auto entries = read_series(dir / "run.vtkhdf.series");
            REQUIRE(entries.size() == std::size_t(i + 1));
            for (int e = 0; e <= i; ++e) {
                CHECK(entries[std::size_t(e)].name == file_name_for("run", steps[e], ".vtkhdf"));
                CHECK(entries[std::size_t(e)].time == double(steps[e]));
            }
        }
        for (int i = 0; i < 3; ++i) {
            const fs::path f = dir / file_name_for("run", steps[i], ".vtkhdf");
            REQUIRE(fs::exists(f));
            verify_vtkhdf(f, snaps[std::size_t(i)], false);
        }
        std::size_t vtkhdf_files = 0, other = 0;
        for (const auto& e : fs::directory_iterator(dir)) (e.path().extension() == ".vtkhdf" ? vtkhdf_files : other)++;
        CHECK(vtkhdf_files == 3);
        CHECK(other == 1);
    }

    SUBCASE("legacy files beside the VTKHDF files; the series lists the VTKHDF files; time in seconds with units") {
        const fs::path dir = base / "b";
        out::FieldOutput fo(dir, "cav", true, true);
        out::Snapshot s = make_snapshot({3, 2, 2}, false);
        s.m_kg_s = std::array<double, 3>{0.01, 1e-3, 2e-4};
        s.step = 100;
        fo.write(s);
        s.step = 200;
        fo.write(s);
        CHECK(fs::exists(dir / "cav_0000000100.vtkhdf"));
        CHECK(fs::exists(dir / "cav_0000000200.vtkhdf"));
        verify_legacy(dir / "cav_0000000100.vtk", s, true);
        const auto entries = read_series(dir / "cav.vtkhdf.series");
        REQUIRE(entries.size() == 2);
        CHECK(entries[0].name == "cav_0000000100.vtkhdf");
        CHECK(entries[1].name == "cav_0000000200.vtkhdf");
        CHECK(near_rel(entries[0].time, 100 * 2e-4, 1e-9));
        CHECK(near_rel(entries[1].time, 200 * 2e-4, 1e-9));
    }

    SUBCASE("a failed write throws Io and leaves the series file as it was") {
        const fs::path dir = base / "c";
        out::FieldOutput fo(dir, "run", true, false);
        auto snap_at = [](std::uint64_t step) {
            out::Snapshot s = make_snapshot({3, 2, 2}, false);
            s.step = step;
            return s;
        };
        fo.write(snap_at(0));
        fo.write(snap_at(100));
        const std::string series_before = slurp(dir / "run.vtkhdf.series");
        REQUIRE_FALSE(series_before.empty());

        fs::create_directories(dir / "run_0000000300.vtkhdf.tmp");
        CHECK(throws_io([&] { fo.write(snap_at(300)); }));
        CHECK(slurp(dir / "run.vtkhdf.series") == series_before);
        CHECK_FALSE(fs::is_regular_file(dir / "run_0000000300.vtkhdf"));

        fs::create_directories(dir / "run_0000000400.vtkhdf" / "keep");
        CHECK(throws_io([&] { fo.write(snap_at(400)); }));
        CHECK(slurp(dir / "run.vtkhdf.series") == series_before);
        CHECK_FALSE(fs::is_regular_file(dir / "run_0000000400.vtkhdf"));

        std::error_code ec;
        fs::remove_all(dir / "run_0000000300.vtkhdf.tmp", ec);
        fs::remove_all(dir / "run_0000000400.vtkhdf", ec);
        fs::remove(dir / "run_0000000400.vtkhdf.tmp", ec);
        fo.write(snap_at(500));
        const auto entries = read_series(dir / "run.vtkhdf.series");
        REQUIRE(entries.size() == 3);
        CHECK(entries[0].name == "run_0000000000.vtkhdf");
        CHECK(entries[1].name == "run_0000000100.vtkhdf");
        CHECK(entries[2].name == "run_0000000500.vtkhdf");
        CHECK(entries[2].time == 500.0);
    }
}

TEST_CASE("VTKHDF reduced rank") {
    const fs::path dir = fresh_dir("io15_reduced_rank");
    SUBCASE("4x3x1: scalar [3,4], 2-component vector [3,4,2], u8 [3,4]") {
        out::Snapshot s = make_snapshot({4, 3, 1}, true, 2);
        const fs::path p = dir / "a.vtkhdf";
        out::write_vtkhdf(p, s);
        verify_vtkhdf(p, s, false);
        Id file(H5Fopen(p.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
        REQUIRE(file.v >= 0);
        const Dataset rho = read_dataset(file.v, "rho", true);
        const Dataset v = read_dataset(file.v, "u", true);
        const Dataset kind = read_dataset(file.v, "kind", false);
        CHECK(rho.dims == std::vector<hsize_t>{3, 4});
        CHECK(v.dims == std::vector<hsize_t>{3, 4, 2});
        CHECK(kind.dims == std::vector<hsize_t>{3, 4});
        REQUIRE(rho.f32.size() == 12);
        CHECK(same_bits(rho.f32[2 * 4 + 3], rho_value(11)));
        CHECK(same_bits(v.f32[(2 * 4 + 3) * 2 + 1], u_value(1, 11)));
        CHECK(kind.u8[2 * 4 + 3] == kind_value(11));
        Id root(H5Gopen2(file.v, "/VTKHDF", H5P_DEFAULT), H5Gclose);
        const auto we = read_attr<std::int64_t>(root.v, "WholeExtent", H5T_NATIVE_INT64, H5T_INTEGER, 8, true, 6);
        CHECK(we[5] == 0);
        read_attr<double>(root.v, "Origin", H5T_NATIVE_DOUBLE, H5T_FLOAT, 8, false, 3);
        read_attr<double>(root.v, "Spacing", H5T_NATIVE_DOUBLE, H5T_FLOAT, 8, false, 3);
        read_attr<double>(root.v, "Direction", H5T_NATIVE_DOUBLE, H5T_FLOAT, 8, false, 9);
    }
    SUBCASE("4x1x1: scalar [4], vector [4,3]") {
        out::Snapshot s = make_snapshot({4, 1, 1});
        const fs::path p = dir / "b.vtkhdf";
        out::write_vtkhdf(p, s);
        verify_vtkhdf(p, s, false);
        Id file(H5Fopen(p.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
        CHECK(read_dataset(file.v, "rho", true).dims == std::vector<hsize_t>{4});
        CHECK(read_dataset(file.v, "u", true).dims == std::vector<hsize_t>{4, 3});
    }
    SUBCASE("1x3x2 keeps the full shape [2,3,1]") {
        out::Snapshot s = make_snapshot({1, 3, 2});
        const fs::path p = dir / "c.vtkhdf";
        out::write_vtkhdf(p, s);
        verify_vtkhdf(p, s, false);
        Id file(H5Fopen(p.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
        CHECK(read_dataset(file.v, "rho", true).dims == std::vector<hsize_t>{2, 3, 1});
        CHECK(read_dataset(file.v, "u", true).dims == std::vector<hsize_t>{2, 3, 1, 3});
    }
    SUBCASE("a restriction of a 3D snapshot to one z-plane follows the same rule") {
        const out::Snapshot whole = make_snapshot({6, 5, 4});
        const std::vector<std::string> all;
        const out::Snapshot r = out::restrict(whole, {0, 0, 2}, {6, 5, 3}, 1, all);
        REQUIRE(r.grid == std::array<u32, 3>{6, 5, 1});
        const fs::path p = dir / "d.vtkhdf";
        out::write_vtkhdf(p, r);
        verify_vtkhdf(p, r, false);
        Id file(H5Fopen(p.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
        const Dataset rho = read_dataset(file.v, "rho", true);
        CHECK(rho.dims == std::vector<hsize_t>{5, 6});
        CHECK(same_bits(rho.f32[3 * 6 + 4], rho_value(4 + 6 * (3 + 5 * 2))));
    }
}

TEST_CASE("VTKHDF refuses a slice normal to y") {
    const fs::path dir = fresh_dir("io15_yslice");
    const out::Snapshot s = make_snapshot({4, 1, 3});
    SUBCASE("write_vtkhdf throws InvalidArgument and writes nothing; the legacy writer accepts the snapshot") {
        const fs::path p = dir / "y.vtkhdf";
        expect_invalid_prefix([&] { out::write_vtkhdf(p, s); }, "IO-15:", "Ny = 1 with Nz > 1");
        CHECK_FALSE(fs::exists(p));
        CHECK_FALSE(fs::exists(fs::path(p) += ".tmp"));
        try {
            out::write_vtkhdf(p, s);
        } catch (const turbolbm::Error& e) {
            CHECK(std::string(e.what()).find("slice normal to y") != std::string::npos);
        }
        const fs::path q = dir / "y.vtk";
        out::write_vtk_legacy(q, s);
        verify_legacy(q, s, false);
    }
    SUBCASE("FieldOutput with both formats writes neither file of that step and leaves the series unchanged") {
        out::FieldOutput fo(dir / "series", "run", true, true);
        out::Snapshot ok = make_snapshot({4, 2, 3});
        ok.step = 1;
        fo.write(ok);
        const std::string before = slurp(dir / "series" / "run.vtkhdf.series");
        REQUIRE_FALSE(before.empty());
        out::Snapshot bad = s;
        bad.step = 2;
        expect_invalid_prefix([&] { fo.write(bad); }, "IO-15:", "y-slice step");
        CHECK_FALSE(fs::exists(dir / "series" / "run_0000000002.vtkhdf"));
        CHECK_FALSE(fs::exists(dir / "series" / "run_0000000002.vtk"));
        CHECK(slurp(dir / "series" / "run.vtkhdf.series") == before);
    }
}

TEST_CASE("paths outside the ANSI code page") {
    const fs::path base = fresh_dir("io15_unicode_path");
    const fs::path dir = base / fs::path(L"한글");
    fs::create_directories(dir);
    out::Snapshot s = make_snapshot({5, 4, 3});
    s.origin_cell = {2, 1, 0};
    SUBCASE("both writers write into the directory") {
        out::write_vtkhdf(dir / "a.vtkhdf", s);
        verify_vtkhdf(dir / "a.vtkhdf", s, false);
        out::write_vtk_legacy(dir / "a.vtk", s);
        verify_legacy(dir / "a.vtk", s, false);
    }
    SUBCASE("FieldOutput writes into a directory it creates") {
        const fs::path sub = dir / fs::path(L"시리즈");
        out::FieldOutput fo(sub, "run", true, true);
        s.step = 7;
        fo.write(s);
        verify_vtkhdf(sub / "run_0000000007.vtkhdf", s, false);
        verify_legacy(sub / "run_0000000007.vtk", s, false);
        const auto entries = read_series(sub / "run.vtkhdf.series");
        REQUIRE(entries.size() == 1);
        CHECK(entries[0].name == "run_0000000007.vtkhdf");
    }
    SUBCASE("forced failures are turbolbm::Error of kind Io and nothing else") {
        const fs::path missing = dir / fs::path(L"없음");
        CHECK(throws_only_io([&] { out::write_vtkhdf(missing / "x.vtkhdf", s); }));
        CHECK(throws_only_io([&] { out::write_vtk_legacy(missing / "x.vtk", s); }));
        fs::create_directories(dir / "blocked.vtkhdf" / "keep");
        CHECK(throws_only_io([&] { out::write_vtkhdf(dir / "blocked.vtkhdf", s); }));
        fs::create_directories(dir / "blocked.vtk" / "keep");
        CHECK(throws_only_io([&] { out::write_vtk_legacy(dir / "blocked.vtk", s); }));
        out::FieldOutput fo(dir / "series", "run", true, false);
        s.step = 1;
        fo.write(s);
        fs::create_directories(dir / "series" / "run_0000000002.vtkhdf.tmp");
        s.step = 2;
        CHECK(throws_only_io([&] { fo.write(s); }));
    }
}

TEST_CASE("series continues, orders, and drops") {
    const fs::path base = fresh_dir("io15_series_more");
    auto snap_at = [](std::uint64_t step) {
        out::Snapshot s = make_snapshot({3, 2, 2}, false);
        s.step = step;
        return s;
    };
    auto times_of = [](const std::vector<SeriesEntry>& e) {
        std::vector<double> t;
        for (const auto& x : e) t.push_back(x.time);
        return t;
    };
    SUBCASE("a new FieldOutput on an existing directory keeps the entries") {
        const fs::path dir = base / "a";
        {
            out::FieldOutput fo(dir, "run", true, false);
            fo.write(snap_at(1));
            fo.write(snap_at(2));
        }
        out::FieldOutput fo2(dir, "run", true, false);
        fo2.write(snap_at(3));
        const auto e = read_series(dir / "run.vtkhdf.series");
        CHECK(times_of(e) == std::vector<double>{1, 2, 3});
        REQUIRE(e.size() == 3);
        CHECK(e[0].name == "run_0000000001.vtkhdf");
        CHECK(e[2].name == "run_0000000003.vtkhdf");
    }
    SUBCASE("the series is updated right after the VTKHDF file, before the legacy file") {
        const fs::path dir = base / "b";
        out::FieldOutput fo(dir, "run", true, true);
        fo.write(snap_at(1));
        fs::create_directories(dir / "run_0000000002.vtk" / "keep");
        CHECK(throws_io([&] { fo.write(snap_at(2)); }));
        CHECK(fs::is_regular_file(dir / "run_0000000002.vtkhdf"));
        CHECK(times_of(read_series(dir / "run.vtkhdf.series")) == std::vector<double>{1, 2});
    }
    SUBCASE("drop_after removes the entries above a step and keeps the files") {
        const fs::path dir = base / "c";
        out::FieldOutput fo(dir, "run", true, false);
        fo.write(snap_at(1));
        fo.write(snap_at(2));
        fo.write(snap_at(3));
        fo.drop_after(1);
        CHECK(times_of(read_series(dir / "run.vtkhdf.series")) == std::vector<double>{1});
        CHECK(fs::exists(dir / "run_0000000002.vtkhdf"));
        CHECK(fs::exists(dir / "run_0000000003.vtkhdf"));
        fo.write(snap_at(2));
        const auto e = read_series(dir / "run.vtkhdf.series");
        CHECK(times_of(e) == std::vector<double>{1, 2});
        REQUIRE(e.size() == 2);
        CHECK(e[1].name == "run_0000000002.vtkhdf");
    }
}

namespace {

out::Snapshot with_names(const std::string& first, const std::string& second) {
    out::Snapshot s = make_snapshot({3, 2, 2}, false);
    s.fields[0].name = first;
    s.fields[1].name = second;
    return s;
}

void expect_name_refused(const out::Snapshot& s, const fs::path& dir, const std::string& what) {
    INFO(what);
    expect_invalid_prefix([&] { out::write_vtkhdf(dir / "n.vtkhdf", s); }, "IO-15:", "write_vtkhdf");
    CHECK_FALSE(fs::exists(dir / "n.vtkhdf"));
    CHECK_FALSE(fs::exists(dir / "n.vtkhdf.tmp"));
    expect_invalid_prefix([&] { out::write_vtk_legacy(dir / "n.vtk", s); }, "IO-15:", "write_vtk_legacy");
    CHECK_FALSE(fs::exists(dir / "n.vtk"));
    const std::vector<std::string> all;
    expect_invalid_prefix([&] { out::restrict(s, {0, 0, 0}, s.grid, 1, all); }, "IO-15:", "restrict");
}

}

TEST_CASE("field names: two fields with the same name are refused") {
    expect_name_refused(with_names("rho", "rho"), fresh_dir("io15_name_duplicate"), "duplicate");
}

TEST_CASE("field names: an empty name is refused") {
    const fs::path dir = fresh_dir("io15_name_empty");
    expect_name_refused(with_names("", "u"), dir, "empty first");
    expect_name_refused(with_names("rho", ""), dir, "empty second");
}

TEST_CASE("field names: characters outside [A-Za-z0-9_] are refused") {
    const fs::path dir = fresh_dir("io15_name_chars");
    for (const std::string bad : {"rho-1", "a b", "a/b", "a.b", "a\\b", "\xEB\x8C\x80", "u\n"}) expect_name_refused(with_names("rho", bad), dir, bad);
    const out::Snapshot ok = with_names("Rho_09", "_u");
    out::write_vtkhdf(dir / "ok.vtkhdf", ok);
    out::write_vtk_legacy(dir / "ok.vtk", ok);
    CHECK(fs::exists(dir / "ok.vtkhdf"));
    CHECK(fs::exists(dir / "ok.vtk"));
}
