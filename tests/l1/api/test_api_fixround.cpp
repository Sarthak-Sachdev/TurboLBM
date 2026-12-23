#include <doctest/doctest.h>

#include <algorithm>
#include <numbers>

#include "api_cases.hpp"
#include "sim/api/support.hpp"
#include "sim/core/run/manifest.hpp"

using namespace turbolbm_api;

namespace {

bool same_rows(const std::vector<std::array<double, 7>>& a, const std::vector<std::array<double, 7>>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t c = 0; c < 7; ++c)
            if (bits(a[i][c]) != bits(b[i][c])) return false;
    return true;
}
bool same_floats(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

void shear_wave(ol::Simulation& sim) { sim.init("u", "0.02*sin(2*pi*y/Ny), 0"); }

std::map<std::string, std::uint64_t> tree_hash(const fs::path& root) {
    std::map<std::string, std::uint64_t> m;
    for (const auto& e : fs::recursive_directory_iterator(root)) {
        if (!e.is_regular_file()) continue;
        std::ifstream in(e.path(), std::ios::binary);
        std::uint64_t h = 1469598103934665603ull;
        char buf[4096];
        while (in.read(buf, sizeof buf) || in.gcount() > 0) {
            for (std::streamsize i = 0; i < in.gcount(); ++i) h = (h ^ static_cast<unsigned char>(buf[i])) * 1099511628211ull;
            if (in.eof()) break;
        }
        m[fs::relative(e.path(), root).generic_string()] = h;
    }
    return m;
}

std::vector<std::uint32_t> words_of(const ol::FieldArray& a) {
    const std::size_t n = static_cast<std::size_t>(cells_of(a.shape));
    const std::size_t w = a.bytes.size() / n;
    std::vector<std::uint32_t> v(n, 0u);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(&v[i], &a.bytes[i * w], w);
    return v;
}
std::uint32_t kind_mask_of(std::array<std::uint32_t, 3> S, int dim, const ModuleFlags& mf) {
    HandSpec hs(S, dim);
    hs.modules = module_list(mf);
    hs.omega = omega_of(0.1);
    return hand_driver(hs)->built.registry.celltypes.find("kind")->mask();
}

std::size_t compare_outputs(const fs::path& a, const fs::path& b) {
    const auto fa = vtkhdf_files(a), fb = vtkhdf_files(b);
    CHECK(fa.size() == fb.size());
    std::size_t n = 0;
    for (const auto& [step, pa] : fa) {
        REQUIRE_MESSAGE(fb.count(step) == 1, "no output file of step " << step << " in " << b.string());
        const H5 ha(pa), hb(fb.at(step));
        for (const char* f : {"rho", "u"}) {
            const std::string ds = std::string("/VTKHDF/PointData/") + f;
            CHECK_MESSAGE(same_floats(ha.floats(ds), hb.floats(ds)), "output " << f << " of step " << step << " differs");
        }
        ++n;
    }
    return n;
}

struct CwdGuard {
    fs::path old = fs::current_path();
    ~CwdGuard() {
        std::error_code ec;
        fs::current_path(old, ec);
    }
};

}

TEST_CASE("finalize is transactional") {
    const fs::path d = out_dir("fix1_finalize_transactional");
    {
        ol::Simulation sim(opts({8, 8, 1}, "D2Q9"));
        sim.set_parameter("no_such_parameter", {1.0});
        const Thrown t1 = catch_error([&] { sim.run(1); });
        const Thrown t2 = catch_error([&] { sim.run(1); });
        const Thrown t3 = catch_error([&] { sim.finalize(); });
        CHECK(t1.thrown);
        CHECK(t2.thrown);
        CHECK(t3.thrown);
        CHECK(t1.kind == t2.kind);
        CHECK_MESSAGE(t1.message == t2.message, t1.message << " | " << t2.message);
        CHECK(t1.message == t3.message);
        CHECK(sim.time() == 0);
        CHECK_FALSE(sim.stopped());
    }
    {
        const fs::path file = d / "a_file";
        {
            std::ofstream f(file);
            f << "x";
        }
        const fs::path ck = d / "ck";
        ol::Simulation sim(opts({8, 8, 1}, "D2Q9"));
        sim.output_fields((file / "sub").string(), {"rho"}, 10);
        sim.checkpoint(ck, 5);
        const Thrown t1 = catch_error([&] { sim.run(1); });
        const Thrown t2 = catch_error([&] { sim.run(1); });
        CHECK(t1.thrown);
        CHECK(t2.thrown);
        CHECK(t1.kind == t2.kind);
        CHECK_MESSAGE(t1.message == t2.message, t1.message << " | " << t2.message);
        CHECK(sim.time() == 0);
        CHECK_FALSE(fs::exists(ck / "run_manifest.toml"));
        CHECK(ckpt_steps(ck).empty());
        CHECK(tmp_dirs(ck) == 0);
        CHECK(fs::is_regular_file(file));
    }
}

TEST_CASE("restart is transactional") {
    const fs::path d = out_dir("fix1_restart_transactional");
    const fs::path good = d / "good";
    {
        ol::Simulation sim(opts({10, 10, 1}, "D2Q9"));
        shear_wave(sim);
        sim.checkpoint(good, 1000000);
        sim.run(5);
        sim.write_checkpoint();
    }
    REQUIRE(ckpt_steps(good) == std::vector<std::uint64_t>{5});
    const fs::path empty = d / "empty";
    fs::create_directories(empty);
    const fs::path broken = d / "broken";
    fs::copy(good, broken, fs::copy_options::recursive);
    {
        std::ofstream f(ckpt_dir(broken, 5) / "block_0.h5", std::ios::binary | std::ios::trunc);
        f << "not an hdf5 file";
    }
    for (const fs::path& bad : {empty, broken}) {
        const Thrown t1 = catch_error([&] { (void)ol::Simulation::restart(bad); });
        const Thrown t2 = catch_error([&] { (void)ol::Simulation::restart(bad); });
        CHECK_MESSAGE(t1.thrown, bad.string());
        CHECK(t2.thrown);
        CHECK(t1.message == t2.message);
        ol::Simulation ok = ol::Simulation::restart(good);
        CHECK(ok.time() == 5);
        ok.run(1);
        CHECK(ok.time() == 6);
    }
}

TEST_CASE("restart from a copied tree") {
    const fs::path d = out_dir("fix2_restart_from_copy");
    const fs::path A = d / "A", B = d / "B";
    const auto declare = [&](ol::Simulation& s, const fs::path& root) {
        shear_wave(s);
        s.checkpoint(root / "ckpt", 10, 2);
        s.output_fields((root / "out").string(), {"rho", "u"}, 10);
    };
    {
        ol::Simulation s(opts({12, 12, 1}, "D2Q9"));
        declare(s, A);
        s.run(20);
    }
    const auto before = tree_hash(A);
    REQUIRE(before.size() > 4);
    fs::copy(A, B, fs::copy_options::recursive);

    ol::Simulation ref(opts({12, 12, 1}, "D2Q9"));
    declare(ref, d / "R");
    ref.run(40);

    {
        ol::Simulation r = ol::Simulation::restart(B / "ckpt");
        CHECK(r.time() == 20);
        r.run(20);
        CHECK(same_bytes(r.field_host("u").bytes, ref.field_host("u").bytes));
        CHECK(same_bytes(r.field_host("rho").bytes, ref.field_host("rho").bytes));
    }
    const auto after = tree_hash(A);
    CHECK_MESSAGE(before == after, "a file under the original tree changed or appeared by the restart from the copy");
    CHECK(vtkhdf_files(A / "out").size() == 2);
    CHECK(ckpt_steps(A / "ckpt") == std::vector<std::uint64_t>{10, 20});
    CHECK(ckpt_steps(B / "ckpt") == std::vector<std::uint64_t>{30, 40});
    const auto fb = vtkhdf_files(B / "out");
    CHECK(fb.size() == 4);
    CHECK(fb.count(30) == 1);
    CHECK(fb.count(40) == 1);
    CHECK(compare_outputs(d / "R" / "out", B / "out") == 4);
}

TEST_CASE("faces win over shapes") {
    out_dir("fix3_faces_win");
    const std::array<std::uint32_t, 3> S{10, 10, 1};
    ModuleFlags mf;
    mf.lattice = "d2q9";
    mf.moving = true;
    const std::uint32_t mask = kind_mask_of(S, 2, mf);
    const std::regex four(R"((^|[^0-9])4([^0-9]|$))");
    const auto warned = [&](const std::vector<std::string>& w) {
        for (const std::string& x : w)
            if (has(x, "IO-8") && std::regex_search(x, four)) return true;
        return false;
    };
    for (const bool faces_first : {true, false}) {
        ol::Simulation sim(opts(S, "D2Q9"));
        const auto faces = [&] {
            sim.boundary("y-", fc_wall());
            sim.boundary("y+", fc_wall());
        };
        const auto shape = [&] { (void)sim.geometry_add(box({2, 9, 0}, {5, 9, 0}), "moving_wall", std::array<double, 3>{0.02, 0.0, 0.0}); };
        if (faces_first) {
            faces();
            shape();
        } else {
            shape();
            faces();
        }
        sim.finalize();
        std::vector<std::uint32_t> w = words_of(sim.field_host("celltype"));
        for (std::uint32_t& x : w) x &= mask;
        const std::uint32_t wall_word = w[lin(S, 5, 0, 0)];
        CHECK(wall_word != 0);
        for (std::uint32_t i = 0; i < 10; ++i) {
            CHECK_MESSAGE(w[lin(S, i, 9, 0)] == wall_word, "faces_first " << faces_first << " cell (" << i << ", 9)");
            CHECK(w[lin(S, i, 0, 0)] == wall_word);
        }
        std::string all;
        for (const std::string& x : sim.warnings()) all += x + "\n";
        CHECK_MESSAGE(warned(sim.warnings()), "no warning names IO-8 and the count 4; warnings: " << all);
    }
    {
        ol::Simulation sim(opts(S, "D2Q9"));
        sim.boundary("y-", fc_wall());
        sim.boundary("y+", fc_wall());
        (void)sim.geometry_add(box({2, 5, 0}, {5, 5, 0}), "moving_wall", std::array<double, 3>{0.02, 0.0, 0.0});
        sim.finalize();
        std::vector<std::uint32_t> w = words_of(sim.field_host("celltype"));
        for (std::uint32_t& x : w) x &= mask;
        CHECK(w[lin(S, 3, 5, 0)] != 0);
        CHECK(w[lin(S, 3, 5, 0)] != w[lin(S, 5, 0, 0)]);
        for (const std::string& x : sim.warnings()) CHECK_MESSAGE(!has(x, "IO-8"), x);
    }
    {
        ol::Simulation sim(opts(S, "D2Q9"));
        sim.boundary("y-", fc_wall());
        sim.boundary("y+", fc_wall());
        (void)sim.geometry_add(box({2, 9, 0}, {5, 9, 0}), "wall");
        sim.finalize();
        for (const std::string& x : sim.warnings()) CHECK_MESSAGE(!has(x, "IO-8"), x);
    }
}

TEST_CASE("modules_dir") {
    const fs::path d = out_dir("fix4_modules_dir");
    const fs::path good = fs::path(TURBOLBM_SOURCE_DIR) / "modules";
    REQUIRE(fs::exists(good / "lattice"));
    const fs::path missing = d / "no_such_modules_folder", hollow = d / "hollow_modules_folder";
    fs::create_directories(hollow);
    for (const fs::path& bad : {missing, hollow}) {
        const Thrown t = catch_error([&] {
            ol::Options o = opts({6, 6, 1}, "D2Q9");
            o.modules_dir = bad;
            ol::Simulation sim(o);
            sim.finalize();
        });
        CHECK_MESSAGE(t.thrown, bad.string() << " was accepted as a module folder");
        CHECK_MESSAGE(has(t.message, bad.filename().string()), t.message);
    }
    const fs::path outdir = d / "o", cwd = d / "cwd_empty";
    fs::create_directories(cwd);
    {
        CwdGuard guard;
        fs::current_path(cwd);
        ol::Options o = opts({6, 6, 1}, "D2Q9");
        o.modules_dir = good;
        ol::Simulation sim(o);
        sim.output_fields(outdir.string(), {"rho"}, 100);
        sim.run(2);
        CHECK(sim.time() == 2);
        const std::string desc = sim.describe();
        const std::size_t at = desc.find("modules: ");
        REQUIRE_MESSAGE(at != std::string::npos, desc);
        std::string line = desc.substr(at + 9, desc.find('\n', at) - at - 9);
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        CHECK_MESSAGE(fs::path(line).is_absolute(), line);
        CHECK_MESSAGE(fs::equivalent(fs::path(line), good), line);
        sim.finalize();
    }
    const toml::table m = read_toml(outdir / "run_manifest.toml");
    const std::string rec = str_of(m, "run.modules_dir");
    REQUIRE_FALSE(rec.empty());
    CHECK(fs::equivalent(fs::path(rec), good));
}

TEST_CASE("force rows survive a restart") {
    const fs::path d = out_dir("fix6_rows_survive_restart");
    std::vector<std::array<double, 7>> rows_a;
    {
        ol::Simulation A(opts(kCase1, "D3Q19", kCase1Nu));
        (void)declare_case1(A, 5, 1000, 5, "drag");
        A.run(30);
        rows_a = A.diagnostic_values("drag");
    }
    REQUIRE(rows_a.size() == 6);
    {
        ol::Simulation B(opts(kCase1, "D3Q19", kCase1Nu));
        (void)declare_case1(B, 5, 1000, 5, "drag");
        B.checkpoint(d / "ck", 1000000);
        B.run(15);
        B.write_checkpoint();
    }
    ol::Simulation C = ol::Simulation::restart(d / "ck");
    C.run(15);
    const auto rows_c = C.diagnostic_values("drag");
    CHECK(rows_c.size() == 6);
    CHECK_MESSAGE(same_rows(rows_c, rows_a), "rows after restart-and-continue differ from the uninterrupted run");
}

TEST_CASE("no output after a failed health check") {
    const fs::path d = out_dir("fix7_no_output_after_failure");
    const fs::path out = d / "out";
    const Thrown t = catch_error([&] {
        ol::Simulation s(opts({8, 8, 1}, "D2Q9"));
        s.init("u", "0.9, 0");
        s.output_fields(out.string(), {"rho"}, 250);
        s.run(1500);
    });
    CHECK(t.thrown);
    CHECK(t.kind == turbolbm::ErrorKind::Numerical);
    const auto files = vtkhdf_files(out);
    for (const std::uint64_t s : {250, 500, 750}) CHECK_MESSAGE(files.count(s) == 1, "no file of step " << s);
    for (const auto& kv : files) CHECK_MESSAGE(kv.first < 1000, "a file of step " << kv.first << " was written at or after the failed check (step 1000)");
}

TEST_CASE("describe in 3D") {
    out_dir("fix8_describe_3d");
    ol::Simulation sim(opts({6, 6, 6}, "D3Q19"));
    for (const char* f : {"x-", "x+", "y-", "y+", "z-", "z+"}) sim.boundary(f, fc_wall());
    const std::string d = sim.describe();
    CHECK_MESSAGE(has(d, "edge x-/y-: wall"), d);
    CHECK_MESSAGE(has(d, "edge y+/z+: wall"), d);
    CHECK_MESSAGE(has(d, "corner x-/y-/z-: wall"), d);
    CHECK_MESSAGE(has(d, "corner x+/y+/z+: wall"), d);
    CHECK_FALSE(has(d, "corner x-/y-: wall"));
}

TEST_CASE("periodic checkpoints, outputs and series") {
    const fs::path d = out_dir("fix9a_periodic_restart");
    const auto declare = [&](ol::Simulation& s, const fs::path& root) {
        (void)declare_case1(s, 4, 1000, 4, "drag");
        s.output_fields((root / "out").string(), {"rho", "u"}, 10);
        s.checkpoint(root / "ckpt", 15, 8);
    };
    std::map<std::string, ol::FieldArray> fu;
    std::vector<std::array<double, 7>> rows_u;
    const fs::path U = d / "U";
    {
        ol::Simulation s(opts(kCase1, "D3Q19", kCase1Nu));
        declare(s, U);
        s.run(60);
        for (const std::string& n : s.field_names()) fu[n] = s.field_host(n);
        rows_u = s.diagnostic_values("drag");
    }
    REQUIRE(rows_u.size() == 15);
    REQUIRE(ckpt_steps(U / "ckpt") == std::vector<std::uint64_t>{15, 30, 45, 60});
    for (const std::uint64_t from : {15, 30}) {
        const fs::path R = d / ("R" + std::to_string(from));
        fs::copy(U, R, fs::copy_options::recursive);
        for (const std::uint64_t s : ckpt_steps(R / "ckpt"))
            if (s > from) fs::remove_all(ckpt_dir(R / "ckpt", s));
        ol::Simulation r = ol::Simulation::restart(R / "ckpt");
        CHECK(r.time() == from);
        r.run(60 - from);
        CHECK(r.time() == 60);
        for (const auto& [n, f] : fu) {
            const ol::FieldArray g = r.field_host(n);
            CHECK_MESSAGE(same_bytes(g.bytes, f.bytes), "field " << n << " differs after the restart from " << from);
            CHECK(g.valid_time == f.valid_time);
        }
        CHECK_MESSAGE(same_rows(r.diagnostic_values("drag"), rows_u), "series rows differ after the restart from " << from);
        CHECK(compare_outputs(U / "out", R / "out") == 6);
        CHECK(series_times(series_files(R / "out").at(0)) == std::vector<double>{10, 20, 30, 40, 50, 60});
    }
}

TEST_CASE("run in pieces") {
    out_dir("fix9b_pieces");
    ol::Simulation a(opts({12, 12, 1}, "D2Q9")), b(opts({12, 12, 1}, "D2Q9"));
    shear_wave(a);
    shear_wave(b);
    a.run(137);
    a.run(1);
    a.run(263);
    b.run(401);
    CHECK(a.time() == 401);
    CHECK(b.time() == 401);
    CHECK(same_bytes(a.field_host("u").bytes, b.field_host("u").bytes));
    CHECK(same_bytes(a.field_host("rho").bytes, b.field_host("rho").bytes));
    ol::Simulation c(opts({12, 12, 1}, "D2Q9"));
    shear_wave(c);
    c.run(1);
    CHECK_FALSE(same_bytes(c.field_host("u").bytes, b.field_host("u").bytes));
}

TEST_CASE("stop, restart, stop, restart") {
    const fs::path d = out_dir("fix9c_two_stops");
    const fs::path dir = d / "run";
    const auto touch = [&] {
        std::ofstream f(dir / "STOP");
        f << "stop\n";
    };
    {
        ol::Simulation ref(opts({12, 12, 1}, "D2Q9"));
        shear_wave(ref);
        ref.run(300);
        const std::vector<std::byte> ru = ref.field_host("u").bytes, rr = ref.field_host("rho").bytes;
        {
            ol::Simulation s(opts({12, 12, 1}, "D2Q9"));
            shear_wave(s);
            s.output_fields(dir.string(), {"rho"}, 100000);
            s.checkpoint(dir, 100000);
            s.finalize();
            touch();
            s.run(1000);
            CHECK(s.stopped());
            CHECK(s.time() == 100);
        }
        {
            ol::Simulation s = ol::Simulation::restart(dir);
            CHECK(s.time() == 100);
            CHECK_FALSE(s.stopped());
            touch();
            s.run(1000);
            CHECK(s.stopped());
            CHECK(s.time() == 200);
            CHECK_FALSE(fs::exists(dir / "STOP"));
            CHECK(str_of(read_toml(dir / "run_manifest.toml"), "run.status") == "stopped");
        }
        ol::Simulation s = ol::Simulation::restart(dir);
        CHECK(s.time() == 200);
        s.run(100);
        CHECK(s.time() == 300);
        CHECK_FALSE(s.stopped());
        CHECK(same_bytes(s.field_host("u").bytes, ru));
        CHECK(same_bytes(s.field_host("rho").bytes, rr));
    }
}

TEST_CASE("cylinder case output") {
    const fs::path d = out_dir("fix9d_cylinder_output");
    const std::array<std::uint32_t, 3> S{40, 16, 1};
    const std::uint64_t N = cells_of(S);
    ol::Simulation sim(opts(S, "D2Q9", 0.05));
    sim.boundary("y-", fc_wall());
    sim.boundary("y+", fc_wall());
    sim.boundary("x-", fc_vel("VelocityInlet", {0.05, 0.0, 0.0}));
    sim.boundary("x+", fc_pressure(1.0));
    (void)sim.geometry_add(shape_of("Cylinder", {{"center", {10, 8, 0}}, {"radius", {3}}, {"axis", {2}}}), "wall");
    sim.output_fields(d.string(), {"rho", "u"}, 20);
    sim.run(40);
    const std::vector<float> rho = floats(sim.field_host("rho").bytes), u = floats(sim.field_host("u").bytes);
    const auto files = vtkhdf_files(d);
    REQUIRE(files.count(40) == 1);
    const H5 h(files.at(40));
    CHECK(h.dims("/VTKHDF/PointData/rho") == std::vector<hsize_t>{16, 40});
    CHECK(h.dims("/VTKHDF/PointData/u") == std::vector<hsize_t>{16, 40, 2});
    CHECK(h.attr_i("VTKHDF", "WholeExtent") == std::vector<std::int64_t>{0, 39, 0, 15, 0, 0});
    CHECK(same_floats(h.floats("/VTKHDF/PointData/rho"), rho));
    const std::vector<float> uf = h.floats("/VTKHDF/PointData/u");
    REQUIRE(uf.size() == 2 * N);
    std::vector<float> uh(2 * N);
    for (std::uint64_t n = 0; n < N; ++n)
        for (std::uint64_t c = 0; c < 2; ++c) uh[c * N + n] = uf[n * 2 + c];
    CHECK(same_floats(uh, u));
    float umax = 0;
    for (std::uint64_t n = 0; n < N; ++n) umax = std::max(umax, std::fabs(u[n]));
    CHECK(umax > 0.01f);
}

TEST_CASE("SI velocity of a moving-wall shape") {
    out_dir("io2_si_velocity");
    const std::array<std::uint32_t, 3> S{12, 10, 8};
    ol::Options o = opts(S, "D3Q19", 0.1);
    o.units = std::array<std::pair<double, double>, 3>{std::pair<double, double>{8.0, 16.0}, std::pair<double, double>{2.0, 0.0625}, std::pair<double, double>{4.0, 1.0}};
    ol::Simulation a(o);
    (void)a.geometry_add(sphere({2.0, 2.5, 2.0}, 1.25, true), "moving_wall", std::array<double, 3>{1.0, 0.0, 0.0});
    ol::Simulation b(opts(S, "D3Q19", 0.1));
    (void)b.geometry_add(sphere({4.0, 5.0, 4.0}, 2.5), "moving_wall", std::array<double, 3>{0.03125, 0.0, 0.0});
    a.finalize();
    b.finalize();
    CHECK(same_bytes(a.field_host("u").bytes, b.field_host("u").bytes));
    CHECK(floats(a.field_host("u").bytes)[lin(S, 4, 5, 4)] == 0.03125f);
    a.run(10);
    b.run(10);
    CHECK(same_bytes(a.field_host("u").bytes, b.field_host("u").bytes));
    const Thrown t = catch_error([&] {
        ol::Simulation c(opts(S, "D3Q19", 0.1));
        (void)c.geometry_add(sphere({2.0, 2.0, 2.0}, 1.0, true), "moving_wall", std::array<double, 3>{1.0, 0.0, 0.0});
    });
    CHECK(t.thrown);
    CHECK(has(t.message, "IO-2"));
}

TEST_CASE("Options streaming selects the streaming module") {
    const fs::path d = out_dir("opt_streaming");
    const auto lid = [&](const std::string& streaming, const fs::path& ck) {
        ol::Options o = opts({10, 10, 1}, "D2Q9", 0.1);
        o.streaming = streaming;
        auto sim = std::make_unique<ol::Simulation>(o);
        for (const char* f : {"x-", "x+", "y-"}) sim->boundary(f, fc_wall());
        sim->boundary("y+", fc_vel("MovingWall", {0.05, 0.0, 0.0}));
        if (!ck.empty()) sim->checkpoint(ck, 1000000);
        sim->run(50);
        return sim;
    };
    const fs::path ck = d / "ck";
    const auto ref = lid("", {});
    const auto two = lid("streaming.two_array", ck);
    const auto bare = lid("two_array", {});
    CHECK(same_bytes(ref->field_host("rho").bytes, two->field_host("rho").bytes));
    CHECK(same_bytes(ref->field_host("u").bytes, two->field_host("u").bytes));
    CHECK(same_bytes(ref->field_host("u").bytes, bare->field_host("u").bytes));
    const std::vector<float> u = floats(ref->field_host("u").bytes);
    CHECK(std::any_of(u.begin(), u.end(), [](float x) { return x != 0.0f; }));
    {
        ol::Simulation sim(opts({10, 10, 1}, "D2Q9", 0.1));
        (void)sim;
        ol::Options o = opts({12, 10, 8}, "D3Q19", 0.1);
        ol::Options o2 = o;
        o2.streaming = "streaming.two_array";
        ol::Simulation a(o), b(o2);
        for (ol::Simulation* s : {&a, &b}) {
            s->boundary("y-", fc_wall());
            s->boundary("y+", fc_wall());
            (void)s->geometry_add(sphere({5, 5, 4}, 2.0), "wall", {}, true);
            s->init("u", "0.02, 0, 0");
            s->run(20);
        }
        CHECK(same_bytes(a.field_host("u").bytes, b.field_host("u").bytes));
        CHECK(same_bytes(a.field_host("rho").bytes, b.field_host("rho").bytes));
    }
    const Thrown t = catch_error([&] {
        ol::Options o = opts({6, 6, 1}, "D2Q9", 0.1);
        o.streaming = "streaming.banana";
        ol::Simulation sim(o);
        sim.finalize();
    });
    CHECK(t.thrown);
    CHECK(t.kind == turbolbm::ErrorKind::Configuration);
    CHECK_MESSAGE(has(t.message, "streaming"), t.message);
    CHECK_MESSAGE(has(t.message, "two_array"), t.message);
    two->write_checkpoint();
    const toml::table c50 = read_toml(ckpt_dir(ck, 50) / "checkpoint.toml");
    const toml::table man = read_toml(ck / "run_manifest.toml");
    CHECK(string_set(c50.at_path("model.modules")).count("streaming.two_array") == 1);
    CHECK(string_set(man.at_path("model.modules")).count("streaming.two_array") == 1);
    ol::Simulation back = ol::Simulation::restart(ck);
    CHECK(back.time() == 50);
    CHECK(same_bytes(back.field_host("u").bytes, two->field_host("u").bytes));
}

TEST_CASE("stop_reason") {
    const fs::path d = out_dir("io24_stop_reason");
    ol::Simulation s(opts({12, 12, 1}, "D2Q9", 0.1));
    s.init("u", "0.02*sin(2*pi*y/Ny), 0");
    s.output_fields((d / "o").string(), {"rho"}, 100000);
    s.checkpoint(d / "o", 100000);
    CHECK(s.stop_reason() == ol::StopReason::none);
    s.run(10);
    CHECK_FALSE(s.stopped());
    CHECK(s.stop_reason() == ol::StopReason::none);
    {
        std::ofstream stop(d / "o" / "STOP");
        stop << "stop" << std::endl;
    }
    s.run(1000);
    CHECK(s.stopped());
    CHECK(s.stop_reason() == ol::StopReason::file);
    CHECK(s.stop_reason() == ol::StopReason::file);
    s.run(5);
    CHECK_FALSE(s.stopped());
    CHECK(s.stop_reason() == ol::StopReason::none);
    ol::Simulation r = ol::Simulation::restart(d / "o");
    CHECK(r.stop_reason() == ol::StopReason::none);
}

TEST_CASE("script option") {
    const fs::path d = out_dir("io25_script");
    const std::string text = "# a case script\nsteps = 20\n";
    const fs::path script = d / fs::path(L"\uD55C\uAE00_case.toml");
    { std::ofstream(script, std::ios::binary) << text; }
    const std::string name_u8 = turbolbm::sim::api::path_to_utf8(script.filename());
    const auto slurp = [](const fs::path& p) {
        std::ifstream in(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };

    ol::Options o = opts({12, 12, 1}, "D2Q9", 0.1);
    o.script = script;
    ol::Simulation s(o);
    s.init("u", "0.02*sin(2*pi*y/Ny), 0");
    s.output_fields((d / "o").string(), {"rho"}, 100000);
    s.checkpoint(d / "o", 100000);
    s.finalize();
    {
        const toml::table m = read_toml(d / "o" / "run_manifest.toml");
        CHECK(str_of(m, "case.script") == name_u8);
        CHECK(str_of(m, "case.sha256").size() == 64);
        CHECK(slurp(d / "o" / "case" / script.filename()) == text);
    }
    fs::remove(script);
    s.run(10);
    s.write_checkpoint();
    {
        const toml::table m = read_toml(d / "o" / "run_manifest.toml");
        CHECK(str_of(m, "run.status") == "completed");
        CHECK(str_of(m, "case.script") == name_u8);
        CHECK(slurp(d / "o" / "case" / script.filename()) == text);
    }
    {
        ol::Simulation r = ol::Simulation::restart(d / "o");
        r.run(5);
        const toml::table m = read_toml(d / "o" / "run_manifest.toml");
        CHECK(str_of(m, "case.script") == name_u8);
        CHECK(slurp(d / "o" / "case" / script.filename()) == text);
    }
    {
        const fs::path second = d / "second.toml";
        { std::ofstream(second, std::ios::binary) << "# second\n"; }
        ol::Simulation r = ol::Simulation::restart(d / "o", second);
        r.run(5);
        const toml::table m = read_toml(d / "o" / "run_manifest.toml");
        CHECK(str_of(m, "case.script") == "second.toml");
        CHECK(slurp(d / "o" / "case" / "second.toml") == "# second\n");
    }
    {
        ol::Options bad = opts({12, 12, 1}, "D2Q9", 0.1);
        bad.script = d / "no_such_script.toml";
        ol::Simulation b(bad);
        b.output_fields((d / "bad_out").string(), {"rho"}, 100000);
        const Thrown t = catch_error([&] { b.finalize(); });
        REQUIRE(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::Io);
        CHECK(has(t.message, "IO-25"));
        CHECK(has(t.message, "no_such_script.toml"));
        CHECK_FALSE(fs::exists(d / "bad_out"));
        const Thrown again = catch_error([&] { b.run(1); });
        CHECK(again.thrown);
    }
    {
        ol::Simulation n(opts({12, 12, 1}, "D2Q9", 0.1));
        n.output_fields((d / "none").string(), {"rho"}, 100000);
        n.run(2);
        CHECK(read_toml(d / "none" / "run_manifest.toml").at_path("case").node() == nullptr);
    }
}
TEST_CASE("stored script hash on restart") {
    const fs::path d = out_dir("io25_stored_hash");
    const fs::path script = d / "run_case.toml", root = d / "o";
    const std::string text = "# the first script\nsteps = 20\n";
    { std::ofstream(script, std::ios::binary) << text; }
    const auto slurp = [](const fs::path& p) {
        std::ifstream in(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    const auto sha = [](const std::string& s) { return turbolbm::sim::run::sha256_hex(std::as_bytes(std::span<const char>(s.data(), s.size()))); };
    const auto io25_warning = [](ol::Simulation& s) {
        for (const std::string& w : s.warnings())
            if (w.find("IO-25") != std::string::npos) return true;
        return false;
    };
    {
        ol::Options o = opts({12, 12, 1}, "D2Q9", 0.1);
        o.script = script;
        ol::Simulation s(o);
        s.init("u", "0.02*sin(2*pi*y/Ny), 0");
        s.output_fields((root).string(), {"rho"}, 100000);
        s.checkpoint(root, 100000);
        s.run(10);
        s.write_checkpoint();
    }
    const std::pair<std::string, std::string> stored = ol::Simulation::stored_script(root);
    CHECK(stored.first == "run_case.toml");
    CHECK(stored.second == sha(text));
    CHECK(ol::Simulation::stored_script(root).second.size() == 64);

    const std::string edited = "# edited later\nsteps = 99\n";
    { std::ofstream(script, std::ios::binary) << edited; }
    {
        ol::Simulation r = ol::Simulation::restart(root);
        r.run(2);
        CHECK_FALSE(io25_warning(r));
        const toml::table m = read_toml(root / "run_manifest.toml");
        CHECK(str_of(m, "case.sha256") == sha(text));
        CHECK(str_of(m, "case.script") == "run_case.toml");
        CHECK(slurp(root / "case" / "run_case.toml") == text);
    }
    fs::remove_all(root / "case");
    {
        ol::Simulation r = ol::Simulation::restart(root);
        CHECK(io25_warning(r));
        r.run(2);
        const toml::table m = read_toml(root / "run_manifest.toml");
        CHECK(str_of(m, "case.sha256") == sha(text));
        CHECK(str_of(m, "case.script") == "run_case.toml");
        CHECK(m.at_path("case.copy").value_or(true) == false);
        CHECK_FALSE(fs::exists(root / "case" / "run_case.toml"));
        CHECK(ol::Simulation::stored_script(root).second == sha(text));
    }
    {
        ol::Simulation r = ol::Simulation::restart(root, script);
        r.run(2);
        CHECK_FALSE(io25_warning(r));
        const toml::table m = read_toml(root / "run_manifest.toml");
        CHECK(str_of(m, "case.sha256") == sha(edited));
        CHECK(slurp(root / "case" / "run_case.toml") == edited);
        CHECK(m.at_path("case.copy").node() == nullptr);
    }
    {
        ol::Simulation n(opts({12, 12, 1}, "D2Q9", 0.1));
        n.output_fields((d / "none").string(), {"rho"}, 100000);
        n.checkpoint(d / "none", 100000);
        n.run(2);
        n.write_checkpoint();
        CHECK(ol::Simulation::stored_script(d / "none").first.empty());
        CHECK(ol::Simulation::stored_script(d / "none").second.empty());
    }
}