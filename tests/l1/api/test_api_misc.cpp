#include <doctest/doctest.h>

#include "api_cases.hpp"

using namespace turbolbm_api;

namespace {

constexpr std::array<std::uint32_t, 3> kCav{8, 8, 8};
constexpr double kLid = 0.05, kLid2 = 0.08;

void declare_cavity(ol::Simulation& sim) {
    for (const char* f : {"x-", "x+", "y-", "y+", "z-"}) sim.boundary(f, fc_wall());
    sim.boundary("z+", fc_vel("MovingWall", {kLid, 0.0, 0.0}));
}
bool is_lid(std::uint32_t i, std::uint32_t j, std::uint32_t k) { return k == 7 && i >= 1 && i <= 6 && j >= 1 && j <= 6; }

HandSpec hand_cavity() {
    HandSpec h(kCav, 3);
    ModuleFlags mf;
    mf.moving = true;
    h.modules = module_list(mf);
    h.omega = omega_of(0.1);
    const std::uint64_t N = cells_of(kCav);
    for (std::uint32_t k = 0; k < 8; ++k)
        for (std::uint32_t j = 0; j < 8; ++j)
            for (std::uint32_t i = 0; i < 8; ++i) {
                const std::size_t n = lin(kCav, i, j, k);
                if (i == 0 || i == 7 || j == 0 || j == 7 || k == 0) h.kind[n] = wall;
                else if (k == 7) {
                    h.kind[n] = moving;
                    h.u[n] = static_cast<float>(kLid);
                }
            }
    (void)N;
    return h;
}

}

TEST_CASE("unit warning through the API") {
    out_dir("core19_through_the_api");
    const auto warned = [&](double u_lat) {
        ol::Options o = opts({6, 6, 6}, "D3Q19", 0.1);
        o.units = std::array<std::pair<double, double>, 3>{std::pair<double, double>{1.0, 32.0}, std::pair<double, double>{1.0, u_lat}, std::pair<double, double>{1.0, 1.0}};
        ol::Simulation sim(o);
        sim.finalize();
        bool any = false;
        for (const std::string& w : sim.warnings()) any = any || has(w, "CORE-19");
        return any;
    };
    CHECK(warned(2e-4));
    CHECK(warned(2.9e-4));
    CHECK_FALSE(warned(3e-4));
    CHECK_FALSE(warned(5e-2));
    ol::Simulation plain(opts({6, 6, 6}, "D3Q19", 0.1));
    plain.finalize();
    for (const std::string& w : plain.warnings()) CHECK_FALSE(has(w, "CORE-19"));
}

TEST_CASE("edit through the API") {
    out_dir("arch25_edit_through_the_api");
    const std::uint64_t N = cells_of(kCav);

    ol::Simulation sim(opts(kCav, "D3Q19", 0.1));
    declare_cavity(sim);
    sim.run(5);
    const ol::FieldArray base = sim.field_host("u");
    REQUIRE(base.valid_time.has_value());
    CHECK(*base.valid_time == 5);
    CHECK(base.components == 3);

    {
        ol::FieldArray bad = base;
        float v;
        const std::size_t at = (lin(kCav, 3, 4, 2)) * sizeof(float);
        std::memcpy(&v, &bad.bytes[at], sizeof v);
        v += 0.001f;
        std::memcpy(&bad.bytes[at], &v, sizeof v);
        const Thrown t = catch_error([&] { sim.field_upload("u", base, bad); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "ARCH-25"), t.message);
        CHECK_MESSAGE(has(t.message, "(3, 4, 2)"), t.message);
        const ol::FieldArray after = sim.field_host("u");
        CHECK(same_bytes(after.bytes, base.bytes));
        CHECK(after.valid_time == base.valid_time);
    }

    ol::FieldArray edited = base;
    std::size_t n_lid = 0;
    for (std::uint32_t j = 0; j < 8; ++j)
        for (std::uint32_t i = 0; i < 8; ++i)
            if (is_lid(i, j, 7)) {
                const float v = static_cast<float>(kLid2);
                std::memcpy(&edited.bytes[lin(kCav, i, j, 7) * sizeof(float)], &v, sizeof v);
                ++n_lid;
            }
    CHECK(n_lid == 36);
    CHECK_NOTHROW(sim.field_upload("u", base, edited));
    sim.run(10);
    CHECK(sim.time() == 15);
    const ApiState api = api_state(sim);

    {
        const HandSpec spec = hand_cavity();
        std::unique_ptr<HandDriver> h = hand_driver(spec);
        h->drv->run(5);
        std::vector<std::byte> u5 = h->drv->read("u");
        CHECK(same_bytes(u5, base.bytes));
        for (std::uint32_t j = 0; j < 8; ++j)
            for (std::uint32_t i = 0; i < 8; ++i)
                if (is_lid(i, j, 7)) {
                    const float v = static_cast<float>(kLid2);
                    std::memcpy(&u5[lin(kCav, i, j, 7) * sizeof(float)], &v, sizeof v);
                }
        h->drv->write_field("u", u5);
        h->drv->run(10);
        const std::vector<std::byte> hu = h->drv->read("u"), hr = h->drv->read("rho"), hc = h->drv->read_field("celltype");
        CHECK_MESSAGE(same_bytes(api.u, hu), "u after the edit differs from the driver, first byte " << first_diff(api.u, hu));
        CHECK(same_bytes(api.rho, hr));
        CHECK(same_bytes(api.celltype, hc));
    }

    {
        ol::Simulation nc(opts(kCav, "D3Q19", 0.1));
        declare_cavity(nc);
        nc.run(5);
        (void)nc.field_host("u");
        nc.run(10);
        CHECK_FALSE(same_bytes(nc.field_host("u").bytes, api.u));
    }

    {
        const ol::FieldArray b15 = sim.field_host("u");
        sim.run(1);
        const Thrown t = catch_error([&] { sim.field_upload("u", b15, b15); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    }
    (void)N;
}

TEST_CASE("refusals through the API: field access") {
    out_dir("arch25_refusals");
    ol::Simulation sim(opts({8, 8, 8}, "D3Q19", 0.1));
    declare_cavity(sim);
    sim.finalize();
    {
        const Thrown t = catch_error([&] { (void)sim.field_host("f"); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "ARCH-25"), t.message);
    }
    {
        const Thrown t = catch_error([&] { (void)sim.field_host("no_such_field"); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    }
    {
        const ol::FieldArray ct = sim.field_host("celltype");
        ol::FieldArray edited = ct;
        edited.bytes[lin(kCav, 3, 3, 3) * (ct.bytes.size() / cells_of(kCav))] = std::byte{1};
        const Thrown t = catch_error([&] { sim.field_upload("celltype", ct, edited); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "IO-6"), t.message);
        CHECK(same_bytes(sim.field_host("celltype").bytes, ct.bytes));
    }
}

TEST_CASE("read policy through the API") {
    out_dir("arch9_read_policy");
    {
        ol::Simulation sim(opts({6, 6, 6}, "D3Q19", 0.1));
        sim.run(7);
        CHECK(sim.field_host("rho").valid_time.value_or(0) == 7);
        CHECK(sim.field_host("u").valid_time.value_or(0) == 7);
    }
    {
        ol::Options o = opts({6, 6, 6}, "D3Q19", 0.1);
        o.policy = "strict";
        ol::Simulation sim(o);
        sim.run(7);
        const Thrown t = catch_error([&] { (void)sim.field_host("rho"); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_NOTHROW((void)sim.field_host("celltype"));
    }
    {
        const Thrown t = catch_error([&] {
            ol::Options o = opts({6, 6, 6}, "D3Q19", 0.1);
            o.policy = "banana";
            ol::Simulation sim(o);
            sim.finalize();
        });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    }
}

TEST_CASE("describe through the API") {
    out_dir("arch23_describe");
    ol::Options o = opts({8, 8, 1}, "D2Q9", 0.1);
    o.storage = "f16s";
    ol::Simulation sim(o);
    sim.boundary("x-", fc_wall());
    sim.boundary("x+", fc_wall());
    sim.boundary("y-", fc_wall());
    sim.boundary("y+", fc_vel("MovingWall", {0.05, 0.0, 0.0}));
    const std::string d = sim.describe();
    CHECK_MESSAGE(has(d, "corner x-/y-: wall"), d);
    CHECK_MESSAGE(has(d, "corner x+/y-: wall"), d);
    CHECK_MESSAGE(has(d, "corner x-/y+: wall"), d);
    CHECK_MESSAGE(has(d, "corner x+/y+: wall"), d);
    CHECK_MESSAGE(has(d, "storage self-test: f16s"), d);
    CHECK_MESSAGE(has(d, "health_combine every 1000 steps"), d);
    const std::string again = sim.describe();
    CHECK(again == d);
}

TEST_CASE("forces on request through the API") {
    out_dir("core23_forces_on_request");
    const std::array<std::uint32_t, 3> S{12, 12, 12};
    std::uint64_t links = 0;
    const auto in_sphere = [](int x, int y, int z) { return (x - 6) * (x - 6) + (y - 6) * (y - 6) + (z - 6) * (z - 6) <= 4; };
    for (int z = 0; z < 12; ++z)
        for (int y = 0; y < 12; ++y)
            for (int x = 0; x < 12; ++x) {
                if (!in_sphere(x, y, z)) continue;
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int c2 = dx * dx + dy * dy + dz * dz;
                            if (c2 == 0 || c2 > 2) continue;
                            if (!in_sphere(x + dx, y + dy, z + dz)) ++links;
                        }
            }
    REQUIRE(links > 100);

    {
        ol::Simulation sim(opts(S, "D3Q19", 0.1));
        const ol::Body b = sim.geometry_add(sphere({6, 6, 6}, 2.0), "wall", {}, true);
        sim.run(6);
        const ol::Simulation::ForceValue f = sim.forces(b);
        CHECK(f.step == 6);
        CHECK(f.links == links);
        for (int a = 0; a < 3; ++a) {
            CHECK(f.force[static_cast<std::size_t>(a)] == 0.0);
            CHECK(std::fabs(f.torque[static_cast<std::size_t>(a)]) < 1e-9);
        }
        const Thrown t = catch_error([&] { (void)sim.diagnostic_values("never_declared"); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    }
    {
        ol::Simulation sim(opts(S, "D3Q19", 0.1));
        sim.init("u", "0.05, 0, 0");
        const ol::Body b = sim.geometry_add(sphere({6, 6, 6}, 2.0), "wall", {}, true);
        sim.run(10);
        const ol::Simulation::ForceValue f = sim.forces(b);
        CHECK(f.step == 10);
        CHECK(f.links == links);
        CHECK(f.force[0] > 1e-6);
        CHECK(std::fabs(f.force[1]) < 1e-4 * f.force[0]);
        CHECK(std::fabs(f.force[2]) < 1e-4 * f.force[0]);
    }
}

TEST_CASE("strict policy with an output at the end of a run") {
    const fs::path d = out_dir("arch9_strict_output");
    ol::Options o = opts({6, 6, 6}, "D3Q19", 0.1);
    o.policy = "strict";
    ol::Simulation sim(o);
    sim.output_fields((d / "out").string(), {"rho"}, 10);
    CHECK_NOTHROW(sim.run(10));
    CHECK(sim.time() == 10);
    CHECK(vtkhdf_files(d / "out").count(10) == 1);
    const Thrown none = catch_error([&] { CHECK(sim.field_host("rho").valid_time.value_or(0) == 10); });
    CHECK_FALSE(none.thrown);
    CHECK_NOTHROW(sim.run(3));
    const Thrown mid = catch_error([&] { (void)sim.field_host("rho"); });
    CHECK(mid.thrown);
    CHECK(mid.kind == turbolbm::ErrorKind::InvalidArgument);
    CHECK_NOTHROW(sim.run(7));
    CHECK(vtkhdf_files(d / "out").count(20) == 1);
}
