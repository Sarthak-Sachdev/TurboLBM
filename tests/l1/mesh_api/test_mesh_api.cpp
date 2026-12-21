#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <regex>
#include <string>
#include <vector>

#include "../../common/test_devices.hpp"
#include "../../l0/mesh/mesh_test_util.hpp"
#include "l1_device.hpp"
#include "model/lattice/lattice.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/api/impl.hpp"
#include "sim/api/support.hpp"
#include "sim/refine/multilevel.hpp"

namespace {

namespace ol = turbolbm;
namespace fs = std::filesystem;
namespace tu = turbolbm::sim::mesh::testutil;
using tu::Tris;
using tu::Vec3;

ol::Options opts(std::array<std::uint32_t, 3> shape) {
    turbolbm::backend::test_cache_root();
    ol::Options o;
    o.shape = shape;
    o.lattice = "D3Q19";
    o.collision.kind = "SRT";
    o.collision.viscosity = 0.1;
    o.storage = "f32";
    o.devices = turbolbm_test::test_devices();
    return o;
}

fs::path out(const std::string& name) {
    const fs::path p = fs::current_path() / "test-output" / "io4_mesh" / name;
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
    return p;
}

std::string u8(const fs::path& p) { return turbolbm::sim::api::path_to_utf8(p); }

ol::ShapeSpec box(Vec3 lo, Vec3 hi) {
    ol::ShapeSpec s;
    s.type = "Box";
    s.args["lo"] = {lo[0], lo[1], lo[2]};
    s.args["hi"] = {hi[0], hi[1], hi[2]};
    return s;
}
ol::ShapeSpec sphere(Vec3 c, double r, bool interpolated = false) {
    ol::ShapeSpec s;
    s.type = "Sphere";
    s.args["center"] = {c[0], c[1], c[2]};
    s.args["radius"] = {r};
    s.interpolated = interpolated;
    return s;
}
ol::ShapeSpec mesh(const fs::path& p, std::vector<std::pair<std::string, std::vector<double>>> transforms = {}, bool repair = false, bool interpolated = false) {
    ol::ShapeSpec s;
    s.type = "Mesh";
    s.path = u8(p);
    s.transforms = std::move(transforms);
    s.repair = repair;
    s.interpolated = interpolated;
    return s;
}

std::vector<std::byte> celltype(ol::Simulation& sim, std::size_t patch = 0) {
    sim.finalize();
    return patch == 0 ? sim.field_host("celltype").bytes : sim.field_host_patch("celltype", patch).bytes;
}

std::string obj_text(const Tris& tris) {
    const turbolbm::sim::mesh::Mesh m = tu::to_mesh(tris);
    std::string s = "# test mesh\n";
    for (const Vec3& v : m.vertices) s += "v " + tu::num17(v[0]) + " " + tu::num17(v[1]) + " " + tu::num17(v[2]) + "\n";
    for (const auto& f : m.triangles) s += "f " + std::to_string(f[0] + 1) + " " + std::to_string(f[1] + 1) + " " + std::to_string(f[2] + 1) + "\n";
    return s;
}

Vec3 rot_z(const Vec3& p, const Vec3& c, double a) {
    const double x = p[0] - c[0], y = p[1] - c[1];
    return {c[0] + std::cos(a) * x - std::sin(a) * y, c[1] + std::sin(a) * x + std::cos(a) * y, p[2]};
}

const Vec3 kC = {20.0, 20.0, 20.0};
const double kR = std::sqrt(1630.0 / 64.0);

struct Lattice1 {
    double origin, dx;
};
const std::vector<Lattice1> kLevels = {{0.0, 1.0}, {9.75, 0.5}, {11.625, 0.25}};

struct SphereMesh {
    Tris tris;
    int subdiv = 0;
    double r_in = 0.0, r_out = 0.0;
};

double plane_distance(const tu::Tri& t, const Vec3& c) {
    const Vec3 n = tu::cross(tu::sub(t[1], t[0]), tu::sub(t[2], t[0]));
    return std::fabs(tu::dot(n, tu::sub(c, t[0]))) / tu::norm(n);
}

SphereMesh sphere_mesh(const std::vector<Lattice1>& levels) {
    for (int s = 3; s <= 6; ++s) {
        SphereMesh m;
        m.subdiv = s;
        m.tris = tu::icosphere(kC, kR, s);
        for (auto& t : m.tris)
            for (Vec3& v : t)
                for (double& x : v) x = static_cast<double>(static_cast<float>(x));
        m.r_in = 1e300;
        for (const auto& t : m.tris) {
            m.r_in = std::min(m.r_in, plane_distance(t, kC));
            for (const Vec3& v : t) m.r_out = std::max(m.r_out, tu::norm(tu::sub(v, kC)));
        }
        const double lo = m.r_in - 1e-6, hi = std::max(kR, m.r_out) + 1e-6;
        std::uint64_t bad = 0;
        for (const Lattice1& L : levels) {
            const long n0 = static_cast<long>(std::ceil((kC[0] - 7.0 - L.origin) / L.dx)), n1 = static_cast<long>(std::floor((kC[0] + 7.0 - L.origin) / L.dx));
            for (long a = n0; a <= n1; ++a)
                for (long b = n0; b <= n1; ++b)
                    for (long c = n0; c <= n1; ++c) {
                        const Vec3 p = {L.origin + static_cast<double>(a) * L.dx, L.origin + static_cast<double>(b) * L.dx, L.origin + static_cast<double>(c) * L.dx};
                        const double d = tu::norm(tu::sub(p, kC));
                        bad += (d >= lo && d <= hi) ? 1 : 0;
                    }
        }
        if (bad == 0) {
            MESSAGE("icosphere: " << s << " subdivisions, " << m.tris.size() << " triangles, R = " << kR << ", r_in = " << m.r_in << ", r_out = " << m.r_out << ", gap " << std::max(kR, m.r_out) - m.r_in);
            return m;
        }
    }
    FAIL("no icosphere up to 6 subdivisions meets the precondition");
    return {};
}

double entry(const Vec3& a, const Vec3& v, double r) {
    const Vec3 ac = tu::sub(a, kC);
    const double A = tu::dot(v, v), B = 2.0 * tu::dot(ac, v), C = tu::dot(ac, ac) - r * r;
    const double disc = B * B - 4.0 * A * C;
    if (disc < 0.0) return std::nan("");
    return (-B - std::sqrt(disc)) / (2.0 * A);
}

struct IbbGrid {
    std::vector<std::uint64_t> cells;
    std::vector<float> q;
    std::size_t comps = 0;
    double dx = 1.0;
    std::function<Vec3(std::uint64_t)> coord;
};

IbbGrid ibb_from(const turbolbm::sim::RawState& st, std::vector<std::uint64_t> cells) {
    IbbGrid r;
    r.cells = std::move(cells);
    const auto it = std::find_if(st.fields.begin(), st.fields.end(), [](const auto& f) { return f.first == "ibb_q"; });
    REQUIRE(it != st.fields.end());
    REQUIRE(!r.cells.empty());
    r.q.resize(it->second.size() / sizeof(float));
    std::memcpy(r.q.data(), it->second.data(), r.q.size() * sizeof(float));
    r.comps = r.q.size() / r.cells.size();
    REQUIRE(r.comps * r.cells.size() == r.q.size());
    REQUIRE(r.comps >= 19u);
    return r;
}

IbbGrid ibb_single(ol::Simulation& sim) {
    sim.finalize();
    auto& impl = ol::SimulationTestAccess::impl(sim);
    const std::vector<turbolbm::sim::RawState> states = impl.engine->raw_states();
    REQUIRE(states.size() == 1u);
    std::vector<std::uint64_t> cells;
    for (const auto& u : states[0].user_lists)
        if (u.field == "ibb_q") cells = u.cells;
    IbbGrid r = ibb_from(states[0], cells);
    const auto g = impl.engine->registry().block();
    r.coord = [g](std::uint64_t n) {
        const auto x = g.coords(n);
        const auto p = g.pad();
        return Vec3{static_cast<double>(x[0]) - p[0], static_cast<double>(x[1]) - p[1], static_cast<double>(x[2]) - p[2]};
    };
    return r;
}

IbbGrid ibb_patch(ol::Simulation& sim, std::size_t p) {
    sim.finalize();
    turbolbm::sim::refine::MultiLevelEngine& ml = *ol::SimulationTestAccess::impl(sim).ml_engine;
    const turbolbm::sim::refine::PatchGeometry g = ml.geometry(p);
    turbolbm::sim::Driver& drv = ml.driver(p);
    IbbGrid r = ibb_from(drv.raw_state(), drv.user_list_cells("ibb_q"));
    r.dx = g.dx;
    r.coord = [g](std::uint64_t n) {
        const std::uint32_t nx = g.shape[0], ny = g.shape[1];
        const auto x = g.coord0(static_cast<std::uint32_t>(n % nx), static_cast<std::uint32_t>((n / nx) % ny), static_cast<std::uint32_t>(n / (static_cast<std::uint64_t>(nx) * ny)));
        return Vec3{x[0], x[1], x[2]};
    };
    return r;
}

void compare_ibb(const IbbGrid& m, const IbbGrid& s, const SphereMesh& sm, const std::string& where) {
    INFO(where);
    CHECK(m.cells == s.cells);
    REQUIRE(m.comps == s.comps);
    if (m.cells != s.cells) return;
    const turbolbm::Lattice& L = turbolbm::lattice("d3q19");
    const double r_hi = std::max(kR, sm.r_out);
    std::uint64_t links = 0, outside = 0, other = 0;
    double widest = 0.0, largest = 0.0;
    const std::size_t E = m.cells.size();
    for (std::size_t e = 0; e < E; ++e) {
        const Vec3 xb = m.coord(m.cells[e]);
        for (std::size_t k = 0; k < m.comps; ++k) {
            const float qm = m.q[k * E + e], qs = s.q[k * E + e];
            bool link = false;
            Vec3 v{};
            if (k >= 1 && k < 19) {
                const auto& c = L.c[k];
                v = {c[0] * m.dx, c[1] * m.dx, c[2] * m.dx};
                link = tu::norm(tu::sub(tu::add(xb, v), kC)) < kR;
            }
            if (!link) {
                other += (qm == qs) ? 0 : 1;
                continue;
            }
            ++links;
            const double l_hi = entry(xb, v, r_hi), l_in = entry(xb, v, sm.r_in);
            REQUIRE(std::isfinite(l_in));
            widest = std::max(widest, l_in - l_hi);
            largest = std::max(largest, std::fabs(static_cast<double>(qm) - static_cast<double>(qs)));
            const bool in = static_cast<double>(qm) >= l_hi - 1e-6 && static_cast<double>(qm) <= l_in + 1e-6 && std::fabs(static_cast<double>(qm) - static_cast<double>(qs)) <= (l_in - l_hi) + 2e-6;
            outside += in ? 0 : 1;
        }
    }
    MESSAGE(where << ": " << E << " entry cells, " << links << " links into the sphere, widest bracket " << widest << " (global bound sqrt(r_hi^2 - r_in^2) / |c| dx = "
                  << std::sqrt(r_hi * r_hi - sm.r_in * sm.r_in) / m.dx << " for |c| = 1), largest |q_mesh - q_sphere| " << largest);
    CHECK(links > 0u);
    CHECK(outside == 0u);
    CHECK(other == 0u);
}

template <class F>
void refused(F declare, const std::string& word, bool io_allowed = false) {
    INFO(word);
    try {
        declare();
        FAIL("accepted: " << word);
    } catch (const turbolbm::Error& e) {
        const std::string msg = e.what();
        INFO(msg);
        CHECK(msg.find("IO-4") != std::string::npos);
        CHECK((e.kind() == turbolbm::ErrorKind::InvalidArgument || (io_allowed && e.kind() == turbolbm::ErrorKind::Io)));
    }
}

}

TEST_CASE("mesh equals box") {
    const fs::path d = out("equals_box");
    const Vec3 lo = {4.5, 3.5, 2.5}, hi = {10.5, 8.5, 7.5};
    const std::array<std::uint32_t, 3> shape = {16, 12, 10};
    tu::write_binary_stl(d / "cube.stl", tu::box_tris(lo, hi));

    const Vec3 c0 = {1.7, -2.2, 0.9};
    Tris tilted = tu::box_tris(tu::sub(c0, {1.5, 1.25, 1.25}), tu::add(c0, {1.5, 1.25, 1.25}));
    for (auto& t : tilted)
        for (Vec3& v : t) v = rot_z(v, c0, 0.3);
    tu::write_ascii_stl(d / "tilted.stl", tilted);
    tu::write_bytes(d / "tilted.obj", obj_text(tilted));
    const std::vector<std::pair<std::string, std::vector<double>>> chain = {{"rotate", {0.0, 0.0, 1.0, -0.3}}, {"fit", {2.0, 5.0}}, {"at", {7.5, 6.0, 5.0}}};

    std::vector<std::byte> want, empty;
    {
        ol::Simulation s(opts(shape));
        s.geometry_add(box(lo, hi), "wall");
        want = celltype(s);
    }
    {
        ol::Simulation s(opts(shape));
        empty = celltype(s);
    }
    REQUIRE(want != empty);
    const auto same_as_box = [&](const ol::ShapeSpec& m, const char* what) {
        ol::Simulation s(opts(shape));
        s.geometry_add(m, "wall");
        CHECK_MESSAGE(celltype(s) == want, what << ": the cells differ from those of the Box");
    };
    same_as_box(mesh(d / "cube.stl"), "binary STL");
    same_as_box(mesh(d / "tilted.stl", chain), "ASCII STL with rotate, fit, at");
    same_as_box(mesh(d / "tilted.obj", chain), "OBJ with rotate, fit, at");
    {
        ol::Simulation s(opts(shape));
        s.geometry_add(mesh(d / "tilted.stl", {{"fit", {2.0, 5.0}}, {"at", {7.5, 6.0, 5.0}}}), "wall");
        CHECK(celltype(s) != want);
    }

    const Vec3 olo = {1.5, 1.5, 1.5}, ohi = {13.5, 10.5, 8.5};
    std::vector<std::byte> want_sub;
    {
        ol::Simulation s(opts(shape));
        ol::ShapeSpec b = box(olo, ohi);
        b.op = "subtract";
        b.with = {box(lo, hi)};
        s.geometry_add(b, "wall");
        want_sub = celltype(s);
    }
    REQUIRE(want_sub != want);
    REQUIRE(want_sub != empty);
    for (const fs::path& p : {d / "cube.stl", d / "tilted.obj"}) {
        ol::Simulation s(opts(shape));
        ol::ShapeSpec b = box(olo, ohi);
        b.op = "subtract";
        b.with = {p.filename() == "cube.stl" ? mesh(p) : mesh(p, chain)};
        s.geometry_add(b, "wall");
        CHECK_MESSAGE(celltype(s) == want_sub, u8(p.filename()) << ": Box - mesh differs from Box - Box");
    }
}

namespace {
void refine(ol::Simulation& s) {
    const std::uint32_t p1 = s.add_refinement({10, 10, 10}, {30, 30, 30});
    const std::uint32_t p2 = s.add_refinement({4, 4, 4}, {36, 36, 36}, p1);
    REQUIRE(p1 == 1u);
    REQUIRE(p2 == 2u);
}
void check_levels(ol::Simulation& s) {
    s.finalize();
    REQUIRE(s.patch_count() == 3u);
    for (std::size_t p = 0; p < 3; ++p) {
        const ol::RefinementPatch info = s.patch_info(p);
        CAPTURE(p);
        CHECK(info.level == p);
        CHECK(info.dx == kLevels[p].dx);
        for (int a = 0; a < 3; ++a) CHECK(std::fabs(std::fmod(info.origin[static_cast<std::size_t>(a)] - kLevels[p].origin, kLevels[p].dx)) < 1e-12);
    }
}
}

TEST_CASE("mesh on refined patches") {
    const fs::path d = out("refined");
    const SphereMesh sm = sphere_mesh(kLevels);
    tu::write_binary_stl(d / "sphere.stl", sm.tris);
    ol::Simulation a(opts({40, 40, 40})), b(opts({40, 40, 40})), e(opts({40, 40, 40}));
    a.geometry_add(mesh(d / "sphere.stl"), "wall");
    b.geometry_add(sphere(kC, kR), "wall");
    refine(a);
    refine(b);
    refine(e);
    check_levels(a);
    for (std::size_t p = 0; p < 3; ++p) {
        CAPTURE(p);
        const std::vector<std::byte> ca = celltype(a, p), cb = celltype(b, p);
        CHECK_MESSAGE(ca == cb, "patch " << p << ": the mesh cells differ from the Sphere cells");
        CHECK(cb != celltype(e, p));
    }
}

TEST_CASE("mesh distances") {
    const fs::path d = out("distances");
    const SphereMesh sm = sphere_mesh(kLevels);
    tu::write_binary_stl(d / "sphere.stl", sm.tris);
    SUBCASE("single level") {
        ol::Simulation a(opts({40, 40, 40})), b(opts({40, 40, 40}));
        a.geometry_add(mesh(d / "sphere.stl", {}, false, true), "wall");
        b.geometry_add(sphere(kC, kR, true), "wall");
        CHECK(celltype(a) == celltype(b));
        compare_ibb(ibb_single(a), ibb_single(b), sm, "single level");
    }
    SUBCASE("refined") {
        ol::Simulation a(opts({40, 40, 40})), b(opts({40, 40, 40}));
        a.geometry_add(mesh(d / "sphere.stl", {}, false, true), "wall");
        b.geometry_add(sphere(kC, kR, true), "wall");
        refine(a);
        refine(b);
        check_levels(a);
        for (std::size_t p = 0; p < 3; ++p) compare_ibb(ibb_patch(a, p), ibb_patch(b, p), sm, "patch " + std::to_string(p));
    }
}

TEST_CASE("open mesh") {
    const fs::path d = out("open");
    const Vec3 lo = {4.5, 3.5, 2.5}, hi = {8.5, 6.5, 10.5};
    const Tris closed = tu::box_tris(lo, hi);
    Tris open(closed.begin(), closed.begin() + 10);
    tu::write_binary_stl(d / "closed.stl", closed);
    tu::write_binary_stl(d / "open.stl", open);
    const std::array<std::uint32_t, 3> shape = {13, 10, 14};
    const auto io5 = [](ol::Simulation& s) {
        std::vector<std::string> r;
        for (const std::string& w : s.warnings())
            if (w.find("IO-5") != std::string::npos) r.push_back(w);
        return r;
    };
    ol::Simulation c(opts(shape));
    c.geometry_add(mesh(d / "closed.stl"), "wall");
    const std::vector<std::byte> want = celltype(c);
    CHECK(io5(c).empty());

    std::vector<std::string> records;
    for (const bool repair : {false, true}) {
        CAPTURE(repair);
        ol::Simulation s(opts(shape));
        s.geometry_add(mesh(d / "open.stl", {}, repair), "wall");
        const std::vector<std::byte> got = celltype(s);
        const std::vector<std::string> r = io5(s);
        REQUIRE(r.size() == 1u);
        records.push_back(r[0]);
        INFO(r[0]);
        CHECK(std::regex_search(r[0], std::regex(R"(\b12\b)")));
        CHECK(r[0].find("repair") != std::string::npos);
        if (repair) CHECK_MESSAGE(got == want, "with repair the cells differ from the closed box");
    }
    if (records.size() == 2u) CHECK(records[0] != records[1]);
}

TEST_CASE("open mesh on a refined patch") {
    const fs::path d = out("open_refined");
    Tris open = tu::box_tris({8.5, 7.5, 6.5}, {12.5, 10.5, 14.5});
    open.erase(open.begin() + 10, open.end());
    tu::write_binary_stl(d / "open.stl", open);
    ol::Simulation s(opts({24, 24, 24}));
    s.geometry_add(mesh(d / "open.stl"), "wall");
    s.add_refinement({4, 4, 4}, {20, 20, 20});
    s.finalize();
    const auto ends_with = [](const std::string& w, const std::string& tail) { return w.size() >= tail.size() && w.compare(w.size() - tail.size(), tail.size(), tail) == 0; };
    std::uint64_t root = 0, patch1 = 0;
    for (const std::string& w : s.warnings()) {
        if (w.find("IO-5") == std::string::npos) continue;
        INFO(w);
        root += ends_with(w, " (patch 0)") ? 1 : 0;
        patch1 += ends_with(w, " (patch 1)") ? 1 : 0;
    }
    CHECK(root == 1u);
    CHECK(patch1 == 1u);
}

TEST_CASE("mesh in SI units") {
    const double m = 0.003;
    const fs::path d = out("si");
    const auto si_opts = [&](std::array<std::uint32_t, 3> shape) {
        ol::Options o = opts(shape);
        o.units = std::array<std::pair<double, double>, 3>{std::pair<double, double>{m, 1.0}, std::pair<double, double>{1.0, 0.1}, std::pair<double, double>{1000.0, 1.0}};
        return o;
    };
    const auto scaled = [](Tris t, double f) {
        for (auto& tri : t)
            for (Vec3& v : tri) v = tu::mul(v, f);
        return t;
    };
    SUBCASE("cube against Box, both si") {
        const Vec3 lo = {4.5, 3.5, 2.5}, hi = {10.5, 8.5, 7.5};
        tu::write_ascii_stl(d / "cube_si.stl", scaled(tu::box_tris(lo, hi), m));
        ol::Simulation a(si_opts({16, 12, 10})), b(si_opts({16, 12, 10})), e(si_opts({16, 12, 10}));
        ol::ShapeSpec ms = mesh(d / "cube_si.stl");
        ms.si = true;
        ol::ShapeSpec bs = box(tu::mul(lo, m), tu::mul(hi, m));
        bs.si = true;
        a.geometry_add(ms, "wall");
        b.geometry_add(bs, "wall");
        const std::vector<std::byte> ca = celltype(a), cb = celltype(b);
        CHECK(ca == cb);
        CHECK(cb != celltype(e));
    }
    SUBCASE("interpolated sphere: SI against lattice units") {
        const SphereMesh sm = sphere_mesh({{0.0, 1.0}});
        tu::write_ascii_stl(d / "sphere_lattice.stl", sm.tris);
        tu::write_ascii_stl(d / "sphere_si.stl", scaled(sm.tris, m));
        ol::Simulation a(si_opts({40, 40, 40})), b(si_opts({40, 40, 40}));
        ol::ShapeSpec ms = mesh(d / "sphere_si.stl", {}, false, true);
        ms.si = true;
        a.geometry_add(ms, "wall");
        b.geometry_add(mesh(d / "sphere_lattice.stl", {}, false, true), "wall");
        CHECK(celltype(a) == celltype(b));
        const IbbGrid qa = ibb_single(a), qb = ibb_single(b);
        CHECK(qa.cells == qb.cells);
        REQUIRE(qa.q.size() == qb.q.size());
        double largest = 0.0;
        for (std::size_t i = 0; i < qa.q.size(); ++i) largest = std::max(largest, std::fabs(static_cast<double>(qa.q[i]) - static_cast<double>(qb.q[i])));
        MESSAGE("SI against lattice: " << qa.cells.size() << " entry cells, largest |dq| " << largest);
        CHECK(largest < 1e-6);
    }
}

TEST_CASE("mesh refusals") {
    const fs::path d = out("refusals");
    const Vec3 lo = {4.5, 3.5, 2.5}, hi = {8.5, 6.5, 6.5};
    tu::write_binary_stl(d / "good.stl", tu::box_tris(lo, hi));
    std::string bytes = tu::binary_stl_bytes(tu::box_tris(lo, hi));
    bytes.resize(84 + 50 * 5);
    tu::write_bytes(d / "truncated.stl", bytes);
    const std::array<std::uint32_t, 3> shape = {12, 10, 10};

    SUBCASE("missing file") {
        refused([&] {
            ol::Simulation s(opts(shape));
            s.geometry_add(mesh(d / "missing.stl"), "wall");
            s.finalize();
        }, "missing file", true);
    }
    SUBCASE("malformed file, read at geometry_add") {
        ol::Simulation s(opts(shape));
        refused([&] { s.geometry_add(mesh(d / "truncated.stl"), "wall"); }, "truncated binary STL", true);
    }
    SUBCASE("unknown transform and wrong count") {
        refused([&] {
            ol::Simulation s(opts(shape));
            s.geometry_add(mesh(d / "good.stl", {{"shear", {1.0}}}), "wall");
            s.finalize();
        }, "unknown transform");
        refused([&] {
            ol::Simulation s(opts(shape));
            s.geometry_add(mesh(d / "good.stl", {{"at", {1.0, 2.0, 3.0, 4.0}}}), "wall");
            s.finalize();
        }, "at with four numbers");
        ol::Simulation s(opts(shape));
        CHECK_NOTHROW(s.geometry_add(mesh(d / "good.stl", {{"scale", {1.0}}, {"at", {6.5, 5.0, 4.5}}}), "wall"));
        CHECK_NOTHROW(s.finalize());
    }
    SUBCASE("a mesh in geometry_add_moving") {
        ol::Motion m;
        m.times = {0.0, 100.0};
        m.position = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
        {
            ol::Simulation s(opts(shape));
            CHECK_NOTHROW(s.geometry_add_moving(sphere({6.0, 5.0, 4.5}, 1.5), m));
        }
        refused([&] {
            ol::Simulation s(opts(shape));
            s.geometry_add_moving(mesh(d / "good.stl"), m);
            s.finalize();
        }, "moving mesh");
    }
    SUBCASE("a mesh in fill") {
        const auto fs_opts = [&] {
            ol::Options o = opts(shape);
            o.collision.kind = "TRT";
            o.free_surface.emplace();
            return o;
        };
        {
            ol::Simulation s(fs_opts());
            CHECK_NOTHROW(s.fill(sphere({6.0, 5.0, 4.5}, 2.0)));
        }
        refused([&] {
            ol::Simulation s(fs_opts());
            s.fill(mesh(d / "good.stl"));
            s.finalize();
        }, "mesh in fill");
        refused([&] {
            ol::Simulation s(fs_opts());
            ol::ShapeSpec b = box({1.5, 1.5, 1.5}, {9.5, 8.5, 8.5});
            b.op = "subtract";
            b.with = {mesh(d / "good.stl")};
            s.fill(b);
            s.finalize();
        }, "mesh operand in fill");
    }
}
