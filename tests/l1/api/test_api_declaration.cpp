#include <doctest/doctest.h>

#include <algorithm>
#include <numbers>

#include "api_cases.hpp"

using namespace turbolbm_api;

namespace {

std::vector<std::uint32_t> words_of(const ol::FieldArray& a) {
    const std::size_t n = static_cast<std::size_t>(cells_of(a.shape));
    REQUIRE(n > 0);
    const std::size_t w = a.bytes.size() / n;
    REQUIRE((w == 1 || w == 2 || w == 4));
    std::vector<std::uint32_t> v(n, 0u);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(&v[i], &a.bytes[i * w], w);
    return v;
}

void expect_equal_states(const ApiState& api, const HandState& hand, const char* when) {
    CHECK_MESSAGE(same_bytes(api.celltype, hand.celltype), when << ": celltype differs from the hand-built case, first byte " << first_diff(api.celltype, hand.celltype));
    CHECK_MESSAGE(same_bytes(api.rho, hand.rho), when << ": rho differs from the hand-built case, first byte " << first_diff(api.rho, hand.rho));
    CHECK_MESSAGE(same_bytes(api.u, hand.u), when << ": u differs from the hand-built case, first byte " << first_diff(api.u, hand.u));
}

}

TEST_CASE("declaration equals driver") {
    out_dir("arch26_declaration_equals_driver");
    const HandSpec spec = hand_case1();

    std::unique_ptr<HandDriver> h = hand_driver(spec);
    HandState hand0{h->drv->read_field("celltype"), h->drv->read("rho"), h->drv->read("u")};
    h->drv->run(30);
    REQUIRE(h->drv->step() == 30);
    HandState hand30{h->drv->read_field("celltype"), h->drv->read("rho"), h->drv->read("u")};

    ol::Simulation sim(opts(kCase1, "D3Q19", kCase1Nu));
    declare_case1(sim);
    sim.finalize();
    CHECK(sim.time() == 0);
    {
        const ol::FieldArray ct = sim.field_host("celltype");
        CHECK(ct.shape == kCase1);
        CHECK(ct.components == 1);
        CHECK((ct.element == "u8" || ct.element == "u16" || ct.element == "u32"));
        CHECK(ct.bytes.size() % cells_of(kCase1) == 0);
        CHECK_FALSE(ct.valid_time.has_value());
    }
    expect_equal_states(api_state(sim), hand0, "time 0");

    {
        std::set<std::uint8_t> kinds(spec.kind.begin(), spec.kind.end());
        CHECK(kinds == std::set<std::uint8_t>{fluid, wall, moving, pressure});
        const std::size_t n_wall = static_cast<std::size_t>(std::count(spec.kind.begin(), spec.kind.end(), wall));
        CHECK(n_wall > 100);
    }

    sim.run(30);
    CHECK(sim.time() == 30);
    CHECK_FALSE(sim.stopped());
    const ol::FieldArray u30 = sim.field_host("u");
    CHECK(u30.valid_time.value_or(999) == 30);
    CHECK(u30.components == 3);
    CHECK(u30.shape == kCase1);
    CHECK(u30.element == "f32");
    CHECK(u30.bytes.size() == 3 * cells_of(kCase1) * 4);
    expect_equal_states(api_state(sim), hand30, "time 30");

    CHECK_FALSE(same_bytes(hand0.u, hand30.u));
    const std::vector<float> uf = floats(hand30.u);
    float umax = 0.0f;
    for (const float x : uf) umax = std::max(umax, std::fabs(x));
    CHECK(umax > 0.01f);

    const std::vector<std::string> names = sim.field_names();
    for (const char* want : {"celltype", "rho", "u"}) CHECK_MESSAGE(std::find(names.begin(), names.end(), want) != names.end(), want << " is not in field_names()");
    CHECK(std::find(names.begin(), names.end(), "f") == names.end());
}

TEST_CASE("face declarations through the API") {
    out_dir("io8_through_the_api");
    ol::Simulation sim(opts({10, 10, 1}, "D2Q9", 0.1));
    sim.boundary("x-", fc_wall());
    sim.boundary("x+", fc_wall());
    sim.boundary("y-", fc_vel("MovingWall", {0.01, 0.0, 0.0}));
    sim.boundary("y-", fc_wall());
    sim.boundary("y+", fc_vel("MovingWall", {0.02, 0.0, 0.0}));
    sim.boundary("y+", fc_vel("MovingWall", {0.05, 0.0, 0.0}));
    sim.finalize();

    const ol::FieldArray ct = sim.field_host("celltype");
    std::uint32_t kind_mask = 0;
    {
        HandSpec hs({10, 10, 1}, 2);
        ModuleFlags mf;
        mf.lattice = "d2q9";
        mf.moving = true;
        hs.modules = module_list(mf);
        hs.omega = omega_of(0.1);
        kind_mask = hand_driver(hs)->built.registry.celltypes.find("kind")->mask();
    }
    REQUIRE(kind_mask != 0);
    std::vector<std::uint32_t> w = words_of(ct);
    for (std::uint32_t& x : w) x &= kind_mask;
    const std::array<std::uint32_t, 3> S{10, 10, 1};
    const std::uint32_t wall_word = w[lin(S, 0, 5, 0)];
    const std::uint32_t lid_word = w[lin(S, 4, 9, 0)];
    CHECK(wall_word != 0);
    CHECK(lid_word != 0);
    CHECK(lid_word != wall_word);
    std::size_t n_solid = 0;
    for (std::uint32_t j = 0; j < 10; ++j)
        for (std::uint32_t i = 0; i < 10; ++i) {
            const std::uint32_t got = w[lin(S, i, j, 0)];
            std::uint32_t want = 0;
            if (i == 0 || i == 9 || j == 0) want = wall_word;
            else if (j == 9) want = lid_word;
            CHECK_MESSAGE(got == want, "cell (" << i << ", " << j << ")");
            n_solid += got != 0;
        }
    CHECK(n_solid == 36);
    const std::array<std::array<std::uint32_t, 2>, 4> corners{{{0, 0}, {9, 0}, {0, 9}, {9, 9}}};
    for (const auto& c : corners) CHECK(w[lin(S, c[0], c[1], 0)] == wall_word);

    const ol::FieldArray u = sim.field_host("u");
    CHECK(u.components == 2);
    const std::vector<float> uf = floats(u.bytes);
    const std::size_t N = 100;
    for (std::uint32_t i = 1; i <= 8; ++i) {
        CHECK(bits(uf[lin(S, i, 9, 0)]) == bits(0.05f));
        CHECK(bits(uf[N + lin(S, i, 9, 0)]) == bits(0.0f));
        CHECK(uf[lin(S, i, 0, 0)] == 0.0f);
    }
    CHECK(uf[lin(S, 0, 9, 0)] == 0.0f);
    CHECK(uf[lin(S, 9, 9, 0)] == 0.0f);

    const std::string d = sim.describe();
    CHECK_MESSAGE(has(d, "corner x-/y-: wall"), d);
    CHECK_MESSAGE(has(d, "corner x-/y+: wall"), d);
    CHECK_MESSAGE(has(d, "corner x+/y+: wall"), d);
}

TEST_CASE("refusals through the API: face declarations") {
    out_dir("io8_refusals");
    {
        const Thrown t = catch_error([&] {
            ol::Simulation sim(opts({6, 6, 1}, "D2Q9"));
            sim.boundary("q-", fc_wall());
            sim.finalize();
        });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "IO-8"), t.message);
    }
    {
        const Thrown t = catch_error([&] {
            ol::Simulation sim(opts({6, 6, 1}, "D2Q9"));
            sim.boundary("x-", fc_vel("Frobnicate", {0, 0, 0}));
            sim.finalize();
        });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "IO-8"), t.message);
    }
    {
        const Thrown t = catch_error([&] {
            ol::Simulation sim(opts({6, 6, 1}, "D2Q9"));
            sim.boundary("z+", fc_wall());
            sim.finalize();
        });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    }
}

TEST_CASE("after finalisation") {
    const fs::path dir = out_dir("io1_after_finalisation");
    ol::Simulation sim(opts({8, 6, 4}, "D3Q19", 0.1));
    sim.add_body_force({1e-5, 0, 0});
    sim.boundary("y-", fc_wall());
    sim.boundary("y+", fc_wall());
    const ol::Body b = sim.geometry_add(sphere({4, 3, 2}, 1.2), "wall", {}, true);
    sim.run(2);
    CHECK(sim.time() == 2);

    const auto refused = [&](const char* what, auto&& call) {
        const Thrown t = catch_error(call);
        CHECK_MESSAGE(t.thrown, what << " did not throw after finalisation");
        CHECK_MESSAGE(t.kind == turbolbm::ErrorKind::InvalidArgument, what);
        CHECK_MESSAGE(t.message.rfind("IO-1", 0) == 0, what << ": the message must start with IO-1: " << t.message);
        CHECK_MESSAGE(has(t.message, "after finalisation"), what << ": " << t.message);
    };
    refused("geometry_add", [&] { (void)sim.geometry_add(sphere({2, 2, 2}, 1.0), "wall"); });
    refused("boundary", [&] { sim.boundary("x-", fc_wall()); });
    refused("init", [&] { sim.init("u", "0.01*y, 0, 0"); });
    refused("add_body_force", [&] { sim.add_body_force({1e-5, 0, 0}); });
    refused("add_subgrid", [&] { sim.add_subgrid("smagorinsky", 0.1); });
    refused("diagnostic_force", [&] { sim.diagnostic_force("late", b, 5); });
    refused("output_fields", [&] { sim.output_fields((dir / "late").string(), {"rho"}, 10); });
    refused("checkpoint", [&] { sim.checkpoint(dir / "late_ckpt", 10); });

    sim.set_parameter("body_force", {2e-5, 0, 0});
    sim.run(3);
    CHECK(sim.time() == 5);
    CHECK(sim.field_host("rho").valid_time.value_or(0) == 5);
}

TEST_CASE("init through the API") {
    out_dir("io28_init_through_the_api");
    const std::array<std::uint32_t, 3> S{10, 8, 6};
    const std::uint64_t N = cells_of(S);
    HandSpec spec(S, 3);
    ModuleFlags mf;
    spec.modules = module_list(mf);
    spec.omega = omega_of(0.1);
    const double H = 7.0, U = 0.05, pi = std::numbers::pi;
    for (std::uint32_t k = 0; k < S[2]; ++k)
        for (std::uint32_t j = 0; j < S[1]; ++j)
            for (std::uint32_t i = 0; i < S[0]; ++i) {
                const std::size_t n = lin(S, i, j, k);
                spec.rho[n] = static_cast<float>(1.0 + 0.01 * std::sin(((2.0 * pi) * i) / S[0]));
                spec.u[n] = static_cast<float>(U * (1.0 - std::pow(j / H, 2.0)));
            }

    ol::Simulation sim(opts(S, "D3Q19", 0.1));
    sim.init("rho", "1 + 0.01*sin(2*pi*x/Nx)");
    sim.init("u", "U*(1-(y/H)**2), 0, 0", {{"U", U}, {"H", H}});
    sim.finalize();
    const ApiState a0 = api_state(sim);
    const HandState h0 = hand_state(spec, 0);
    CHECK(same_bytes(a0.rho, h0.rho));
    CHECK(same_bytes(a0.u, h0.u));
    CHECK(same_bytes(a0.celltype, h0.celltype));
    const std::vector<float> rf = floats(a0.rho), uf = floats(a0.u);
    double worst_rho = 0.0, worst_u = 0.0;
    for (std::uint32_t k = 0; k < S[2]; ++k)
        for (std::uint32_t j = 0; j < S[1]; ++j)
            for (std::uint32_t i = 0; i < S[0]; ++i) {
                const std::size_t n = lin(S, i, j, k);
                worst_rho = std::max(worst_rho, std::fabs(rf[n] - (1.0 + 0.01 * std::sin(2.0 * pi * i / S[0]))));
                worst_u = std::max(worst_u, std::fabs(uf[n] - U * (1.0 - (j / H) * (j / H))));
                worst_u = std::max(worst_u, static_cast<double>(std::fabs(uf[N + n]) + std::fabs(uf[2 * N + n])));
            }
    CHECK(worst_rho < 1e-6);
    CHECK(worst_u < 1e-6);

    sim.run(10);
    const ApiState a10 = api_state(sim);
    const HandState h10 = hand_state(spec, 10);
    CHECK(same_bytes(a10.rho, h10.rho));
    CHECK(same_bytes(a10.u, h10.u));
}

TEST_CASE("refusals through the API: field values") {
    out_dir("io28_refusals");
    const auto run_case = [&](const char* field, const char* text, std::map<std::string, double> c = {}) {
        return catch_error([&] {
            ol::Simulation sim(opts({6, 6, 2}, "D3Q19"));
            sim.init(field, text, std::move(c));
            sim.finalize();
        });
    };
    {
        const Thrown t = run_case("u", "0.01*q, 0, 0");
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "IO-28"), t.message);
    }
    {
        const Thrown t = run_case("u", "1, 2");
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "IO-28"), t.message);
    }
    {
        const Thrown t = run_case("u", "1+, 0, 0");
        CHECK(t.thrown);
        CHECK_MESSAGE(has(t.message, "IO-28"), t.message);
    }
    {
        const Thrown t = run_case("u", "sqrt(x-3), 0, 0");
        CHECK(t.thrown);
        CHECK_MESSAGE(has(t.message, "IO-28"), t.message);
    }
    {
        const Thrown t = run_case("nonexistent", "1");
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    }
}

TEST_CASE("shapes through the API") {
    out_dir("io1_shapes_through_the_api");
    const std::array<std::uint32_t, 3> S{16, 16, 16};
    const std::uint64_t N = cells_of(S);
    HandSpec spec(S, 3);
    ModuleFlags mf;
    mf.moving = mf.force_body = true;
    spec.modules = module_list(mf);
    spec.omega = omega_of(0.1);

    ol::Simulation sim(opts(S, "D3Q19", 0.1));
    const std::array<double, 3> v_sphere{0.02, 0.0, 0.01};
    const ol::Body b1 = sim.geometry_add(sphere({4, 4, 4}, 2.0), "moving_wall", v_sphere, true);
    const ol::Body b2 = sim.geometry_add(box({9, 1, 1}, {12, 3, 4}), "wall", {}, true);
    sim.geometry_add(shape_of("Cylinder", {{"center", {12, 12, 8}}, {"radius", {2.5}}, {"axis", {2}}, {"length", {4}}}), "wall");
    sim.geometry_add(shape_of("Cone", {{"base", {3, 12, 1}}, {"axis", {2}}, {"radius", {3.3}}, {"height", {3}}}), "wall");
    sim.geometry_add(shape_of("Torus", {{"center", {4, 4, 12}}, {"axis", {2}}, {"major", {3}}, {"minor", {1.2}}}), "wall");
    sim.geometry_add(shape_of("HalfSpace", {{"point", {0, 0, 14.5}}, {"normal", {0, 0, -1}}}), "wall");
    {
        ol::ShapeSpec s = box({1, 7, 6}, {8, 12, 9});
        s.op = "subtract";
        s.with.push_back(sphere({4.5, 9.5, 7.5}, 2.2));
        sim.geometry_add(s, "wall");
    }
    {
        ol::ShapeSpec s = box({9, 6, 12}, {14, 9, 14});
        s.op = "intersect";
        s.with.push_back(sphere({11.5, 7.5, 13}, 2.4));
        sim.geometry_add(s, "wall");
    }
    {
        ol::ShapeSpec s = sphere({14.5, 3.5, 8.5}, 1.2);
        s.op = "union";
        s.with.push_back(sphere({14.5, 3.5, 10}, 1.2));
        sim.geometry_add(s, "wall");
    }
    CHECK(b1.id != b2.id);

    const auto in_sphere = [](double x, double y, double z, double cx, double cy, double cz, double r) { return (x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz) <= r * r; };
    const auto in_box = [](double x, double y, double z, std::array<double, 3> lo, std::array<double, 3> hi) { return x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2]; };
    std::size_t count[10] = {};
    for (std::uint32_t k = 0; k < S[2]; ++k)
        for (std::uint32_t j = 0; j < S[1]; ++j)
            for (std::uint32_t i = 0; i < S[0]; ++i) {
                const std::size_t n = lin(S, i, j, k);
                const double x = i, y = j, z = k;
                const auto put = [&](int which, std::uint8_t kind_, std::uint8_t user_) {
                    spec.kind[n] = kind_;
                    spec.user[n] = user_;
                    ++count[which];
                };
                if (in_sphere(x, y, z, 4, 4, 4, 2.0)) {
                    put(1, moving, 1);
                    for (int a = 0; a < 3; ++a) spec.u[static_cast<std::size_t>(a) * N + n] = static_cast<float>(v_sphere[static_cast<std::size_t>(a)]);
                }
                if (in_box(x, y, z, {9, 1, 1}, {12, 3, 4})) put(2, wall, 2);
                if ((x - 12) * (x - 12) + (y - 12) * (y - 12) <= 6.25 && std::fabs(z - 8) <= 2.0) put(3, wall, 0);
                {
                    const double s = z - 1.0;
                    const double radial = std::sqrt((x - 3) * (x - 3) + (y - 12) * (y - 12));
                    if (s >= 0.0 && s <= 3.0 && radial <= 3.3 * (1.0 - s / 3.0)) put(4, wall, 0);
                }
                {
                    const double rad = std::sqrt((x - 4) * (x - 4) + (y - 4) * (y - 4));
                    if (std::sqrt((rad - 3.0) * (rad - 3.0) + (z - 12) * (z - 12)) <= 1.2) put(5, wall, 0);
                }
                if (-(z - 14.5) <= 0.0) put(6, wall, 0);
                if (in_box(x, y, z, {1, 7, 6}, {8, 12, 9}) && !in_sphere(x, y, z, 4.5, 9.5, 7.5, 2.2)) put(7, wall, 0);
                if (in_box(x, y, z, {9, 6, 12}, {14, 9, 14}) && in_sphere(x, y, z, 11.5, 7.5, 13, 2.4)) put(8, wall, 0);
                if (in_sphere(x, y, z, 14.5, 3.5, 8.5, 1.2) || in_sphere(x, y, z, 14.5, 3.5, 10, 1.2)) put(9, wall, 0);
            }
    for (int w = 1; w <= 9; ++w) CHECK_MESSAGE(count[w] > 0, "shape " << w << " is empty in the hand arrays");
    CHECK(in_sphere(6, 4, 4, 4, 4, 4, 2.0));
    CHECK(spec.kind[lin(S, 6, 4, 4)] == moving);
    CHECK(count[1] == 33);

    sim.finalize();
    const HandState h0 = hand_state(spec, 0);
    const ApiState a0 = api_state(sim);
    expect_equal_states(a0, h0, "time 0");
    sim.run(10);
    expect_equal_states(api_state(sim), hand_state(spec, 10), "time 10");
}

TEST_CASE("more than 3 force bodies") {
    out_dir("io13_force_body_limit");
    const Thrown t = catch_error([&] {
        ol::Simulation sim(opts({12, 12, 4}, "D3Q19"));
        for (int b = 0; b < 4; ++b) (void)sim.geometry_add(sphere({2.0 + 2.5 * b, 5, 2}, 0.6), "wall", {}, true);
        sim.finalize();
    });
    CHECK(t.thrown);
    CHECK(t.kind == turbolbm::ErrorKind::Configuration);
    CHECK_MESSAGE(has(t.message, "IO-13"), t.message);
    CHECK_NOTHROW([&] {
        ol::Simulation sim(opts({12, 12, 4}, "D3Q19"));
        for (int b = 0; b < 3; ++b) (void)sim.geometry_add(sphere({2.0 + 2.5 * b, 5, 2}, 0.6), "wall", {}, true);
        sim.finalize();
    }());
}

TEST_CASE("units SI equals lattice") {
    out_dir("core18_units_si_equals_lattice");
    const std::array<std::uint32_t, 3> S{12, 10, 8};
    ol::Options si = opts(S, "D3Q19", 0.1);
    si.units = std::array<std::pair<double, double>, 3>{std::pair<double, double>{8.0, 16.0}, std::pair<double, double>{2.0, 0.0625}, std::pair<double, double>{4.0, 1.0}};

    ol::Simulation a(si);
    a.boundary("y-", fc_wall());
    a.boundary("y+", fc_wall());
    (void)a.geometry_add(sphere({2.0, 2.5, 2.0}, 1.25, true), "wall");
    a.init("u", "0.5*y, 0, 0", {}, true);
    a.init("rho", "4 + x/64", {}, true);

    ol::Simulation b(opts(S, "D3Q19", 0.1));
    b.boundary("y-", fc_wall());
    b.boundary("y+", fc_wall());
    (void)b.geometry_add(sphere({4.0, 5.0, 4.0}, 2.5), "wall");
    b.init("u", "y/128, 0, 0");
    b.init("rho", "1 + x/512");

    a.finalize();
    b.finalize();
    const std::optional<std::array<double, 3>> mks = a.units_m_kg_s();
    REQUIRE(mks.has_value());
    CHECK((*mks)[0] == 0.5);
    CHECK((*mks)[1] == 0.5);
    CHECK((*mks)[2] == 0.015625);
    CHECK_FALSE(b.units_m_kg_s().has_value());

    const ApiState sa0 = api_state(a), sb0 = api_state(b);
    CHECK(same_bytes(sa0.celltype, sb0.celltype));
    CHECK(same_bytes(sa0.rho, sb0.rho));
    CHECK(same_bytes(sa0.u, sb0.u));
    CHECK(std::any_of(sa0.celltype.begin(), sa0.celltype.end(), [](std::byte x) { return x != std::byte{0}; }));
    CHECK(std::fabs(floats(sa0.u)[lin(S, 3, 4, 3)] - 4.0f / 128.0f) < 1e-6f);
    CHECK(std::fabs(floats(sa0.rho)[lin(S, 11, 3, 3)] - (1.0f + 11.0f / 512.0f)) < 1e-6f);

    a.run(20);
    b.run(20);
    const ApiState sa = api_state(a), sb = api_state(b);
    CHECK(same_bytes(sa.celltype, sb.celltype));
    CHECK(same_bytes(sa.rho, sb.rho));
    CHECK_MESSAGE(same_bytes(sa.u, sb.u), "u after 20 steps differs, first byte " << first_diff(sa.u, sb.u));
}

TEST_CASE("SI without units is refused") {
    out_dir("io2_si_without_units");
    {
        const Thrown t = catch_error([&] {
            ol::Simulation sim(opts({8, 8, 4}, "D3Q19"));
            (void)sim.geometry_add(sphere({2.0, 2.0, 2.0}, 1.0, true), "wall");
            sim.finalize();
        });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "IO-2"), t.message);
    }
    {
        const Thrown t = catch_error([&] {
            ol::Simulation sim(opts({8, 8, 4}, "D3Q19"));
            sim.init("u", "0.1*y, 0, 0", {}, true);
            sim.finalize();
        });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "IO-2"), t.message);
    }
}
