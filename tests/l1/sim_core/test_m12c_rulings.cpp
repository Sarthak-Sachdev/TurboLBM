#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "../collision/collision_rig.hpp"
#include "m12c_rig.hpp"
#include "model/collision/mrt.hpp"
#include "model/lattice/lattice.hpp"

using namespace turbolbm_m12c;
using turbolbm_m12b::config16;

namespace {

constexpr std::size_t kCells = 8u * 6u * 4u;
const double kBodyForce[3] = {1e-4, 3e-5, 2e-5};

md::ModelConfig mrt_driver_config(double omega) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.mrt.d3q19", "force.uniform", "output.fields"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    md::MrtRates mr;
    mr.omega = omega;
    cfg.params["mrt_q"] = md::ParamValue{md::mrt_collision_matrix(turbolbm::lattice("d3q19"), mr), false};
    cfg.params["body_force"] = md::ParamValue{{kBodyForce[0], kBodyForce[1], kBodyForce[2]}, false};
    return cfg;
}

State random_state(std::uint32_t wall_code) {
    State s(kCells);
    std::mt19937 g(20261118);
    for (std::size_t n = 0; n < kCells; ++n) {
        const bool is_wall = turbolbm_m09b::uniform(g) < 0.1;
        const double rho = 1.0 + 0.01 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        double u[3];
        for (double& c : u) c = 0.05 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        s.celltype[n] = is_wall ? wall_code : 0u;
        s.rho[n] = is_wall ? 1.0f : static_cast<float>(rho);
        for (std::size_t a = 0; a < 3; ++a) s.u[a * kCells + n] = is_wall ? 0.0f : static_cast<float>(u[a]);
    }
    return s;
}

long long vtime_or_refused(const sm::Driver& d, const std::string& field) {
    try {
        return vtime(d, field);
    } catch (const turbolbm::Error& e) {
        CHECK((e.kind() == turbolbm::ErrorKind::InvalidArgument));
        return -2;
    }
}

}

TEST_CASE("the driver binds the array parameter mrt_q: D3Q19 MRT through the driver equals the rig, bit for bit") {
    constexpr std::uint32_t kSteps = 6;

    turbolbm_m15a::RigOptions o;
    o.lattice = "d3q19";
    o.modules = {"collision.mrt.d3q19", "force.uniform"};
    o.block = {8, 6, 4};
    md::MrtRates mr;
    mr.omega = 1.7;
    o.params["mrt_q"] = md::ParamValue{md::mrt_collision_matrix(turbolbm::lattice("d3q19"), mr), false};
    o.params["body_force"] = md::ParamValue{{kBodyForce[0], kBodyForce[1], kBodyForce[2]}, false};
    turbolbm_m15a::Program prog(o);
    const State s = random_state(prog.wall_code());
    turbolbm_m15a::Run run(prog, s.celltype, s.rho, s.u);
    run.launch("tag_wall_adjacent", 0);
    run.launch("init_f", 0);
    for (std::uint32_t t = 0; t < kSteps; ++t) run.launch("fused_main_lean", t % 2);
    const std::vector<std::uint8_t> rig_pop = run.raw("pop");

    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    be::Device& dev = be::test_device();
    sm::BuiltModel built = sm::build_model(dev, reg, mrt_driver_config(1.7));
    sm::Schedule sch = turbolbm_m12b::computed_schedule(reg, built);
    sch.setup.erase(std::remove_if(sch.setup.begin(), sch.setup.end(), [](const sm::ScheduledPass& p) { return p.name == "prepare"; }), sch.setup.end());
    sm::Driver drv(dev, built, std::move(sch));
    turbolbm_m09b::load_state(drv, built, s);
    drv.setup();
    drv.run(kSteps, "lean");
    const std::vector<std::byte> f = drv.read_field("f");

    REQUIRE(f.size() == rig_pop.size());
    CHECK(std::memcmp(f.data(), rig_pop.data(), f.size()) == 0);
    std::vector<std::byte> init_only;
    {
        sm::BuiltModel b2 = sm::build_model(dev, reg, mrt_driver_config(1.7));
        sm::Driver d2(dev, b2, turbolbm_m12b::computed_schedule(reg, b2));
        turbolbm_m09b::load_state(d2, b2, s);
        d2.setup();
        init_only = d2.read_field("f");
    }
    REQUIRE(init_only.size() == f.size());
    CHECK(differing(f, init_only) > 0);

    sm::BuiltModel b3 = sm::build_model(dev, reg, mrt_driver_config(1.2));
    sm::Driver d3(dev, b3, turbolbm_m12b::computed_schedule(reg, b3));
    turbolbm_m09b::load_state(d3, b3, s);
    d3.setup();
    d3.run(kSteps, "lean");
    CHECK(differing(f, d3.read_field("f")) > 0);

    drv.run(1, "writing");
    run.launch("fused_main_writing", kSteps % 2);
    const std::vector<float> rho_rig = run.floats("rho"), u_rig = run.floats("u");
    CHECK(differing(floats_of(drv.read_field("rho")), rho_rig) == 0);
    CHECK(differing(floats_of(drv.read_field("u")), u_rig) == 0);
}

TEST_CASE("a time table on omega of an MRT program is an unknown parameter; a table on an array parameter is refused") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    be::Device& dev = be::test_device();
    sm::BuiltModel built = sm::build_model(dev, reg, mrt_driver_config(1.7));
    sm::Driver drv(dev, built, turbolbm_m12b::computed_schedule(reg, built));
    turbolbm_m09b::load_state(drv, built, random_state(built.registry.celltypes.find("kind")->code("wall")));

    const Thrown t = catch_error([&] { drv.set_parameter("omega", make_table({0.0, 100.0}, {{1.0}, {1.9}})); });
    REQUIRE(t.thrown);
    CHECK(contains(t.what, "omega"));

    const Thrown q = catch_error([&] { drv.set_parameter("mrt_q", make_table({0.0, 10.0}, {std::vector<double>(361, 0.0), std::vector<double>(361, 0.0)})); });
    REQUIRE(q.thrown);
    CHECK((q.kind == turbolbm::ErrorKind::Configuration));
    CHECK(contains(q.what, "mrt_q"));

    drv.setup();
    drv.run(3, "lean");
    CHECK(drv.step() == 3);
}

TEST_CASE("kernel arguments are resolved when the driver is built: an unknown name is an error at construction") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    be::Device& dev = be::test_device();
    const md::ModelConfig cfg = config16();

    const auto rename_arg = [&](sm::BuiltModel& b, const std::string& kernel, md::ArgSource::Kind kind, const std::string& to) {
        for (md::KernelInfo& k : b.source.kernels)
            if (k.name == kernel)
                for (md::KernelArg& a : k.args)
                    if (a.src.kind == kind) {
                        a.name = to;
                        return;
                    }
        FAIL("kernel " << kernel << " has no argument of that kind");
    };

    SUBCASE("a parity argument that the kernel does not have: thrown by the constructor, before any launch") {
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        rename_arg(built, "fused_main_lean", md::ArgSource::Kind::parity, "no_such_parity_arg");
        const sm::Schedule sched = turbolbm_m12b::computed_schedule(reg, built);
        const Thrown t = catch_error([&] { sm::Driver d(dev, built, sched); });
        REQUIRE(t.thrown);
        CHECK(contains(t.what, "no_such_parity_arg"));
        CHECK(contains(t.what, "fused_main_lean"));
    }
    SUBCASE("the same for the writing kernel and for the on-demand kernel (the pass is not in the first step class)") {
        for (const char* kernel : {"fused_main_writing", "fused_main_moments"}) {
            CAPTURE(kernel);
            sm::BuiltModel built = sm::build_model(dev, reg, cfg);
            rename_arg(built, kernel, md::ArgSource::Kind::parity, "no_such_parity_arg");
            const sm::Schedule sched = turbolbm_m12b::computed_schedule(reg, built);
            const Thrown t = catch_error([&] { sm::Driver d(dev, built, sched); });
            REQUIRE(t.thrown);
            CHECK(contains(t.what, "no_such_parity_arg"));
        }
    }
    SUBCASE("a field argument that the kernel does not have (core behaviour, kept)") {
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        rename_arg(built, "fused_main_writing", md::ArgSource::Kind::field, "no_such_field_arg");
        const sm::Schedule sched = turbolbm_m12b::computed_schedule(reg, built);
        const Thrown t = catch_error([&] { sm::Driver d(dev, built, sched); });
        REQUIRE(t.thrown);
        CHECK(contains(t.what, "no_such_field_arg"));
    }
    SUBCASE("a driver that was built runs: nothing is looked up by name afterwards (the first launch does not throw)") {
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        sm::Driver d(dev, built, turbolbm_m12b::computed_schedule(reg, built));
        turbolbm_m09b::load_state(d, built, turbolbm_m12b::random_walled_16(built));
        CHECK_NOTHROW(d.setup());
        CHECK_NOTHROW(d.run(2));
        CHECK_NOTHROW(d.run(1, "writing"));
        CHECK_NOTHROW(d.read("rho"));
    }
}

TEST_CASE("step argument u64: a u32 step argument is refused at construction naming kernel and argument") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    be::Device& dev = be::test_device();
    sm::BuiltModel built = sm::build_model(dev, reg, config16());
    for (md::KernelInfo& k : built.source.kernels)
        if (k.name == "fused_main_lean") {
            md::KernelArg a;
            a.name = "step";
            a.type = turbolbm::ArgType::u32;
            a.src.kind = md::ArgSource::Kind::step;
            a.src.name = "step";
            k.args.push_back(a);
        }
    const sm::Schedule sched = turbolbm_m12b::computed_schedule(reg, built);
    const Thrown t = catch_error([&] { sm::Driver d(dev, built, sched); });
    REQUIRE(t.thrown);
    CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
    CHECK(contains(t.what, "fused_main_lean"));
    CHECK(contains(t.what, "step"));
}

TEST_CASE("valid_time after setup(): 0 for every derived field that the moments-only pass writes") {
    SUBCASE("rho, u and the derived fields of a module") {
        ProbeRig p;
        sm::Driver& d = p.r.drv;
        for (const char* f : {"rho", "u", "probe_scalar", "probe_array", "probe_int"}) {
            CAPTURE(f);
            CHECK(vtime(d, f) == -1);
        }
        d.setup();
        for (const char* f : {"rho", "u", "probe_scalar", "probe_array", "probe_int"}) {
            CAPTURE(f);
            CHECK(vtime(d, f) == 0);
        }
        CHECK(catch_error([&] { (void)d.valid_time("f"); }).kind == turbolbm::ErrorKind::InvalidArgument);

        d.run(5, "lean");
        for (const char* f : {"rho", "probe_scalar"}) CHECK(vtime(d, f) == 0);
        d.run(1, "writing");
        for (const char* f : {"rho", "u", "probe_scalar", "probe_array", "probe_int"}) {
            CAPTURE(f);
            CHECK(vtime(d, f) == 5);
        }
        d.setup();
        for (const char* f : {"rho", "u", "probe_scalar", "probe_array", "probe_int"}) {
            CAPTURE(f);
            CHECK(vtime(d, f) == 0);
        }
        CHECK(d.step() == 0);
    }
    SUBCASE("derived_outputs {rho}: the fields that the moments-only kernel does not write are not valid at 0") {
        md::ModelConfig cfg = config16();
        cfg.derived_outputs = {"rho"};
        md::ModuleRegistry plain;
        plain.load_tree(turbolbm_m08::modules_root());
        Rig r(plain, cfg);
        r.drv.setup();
        CHECK(vtime(r.drv, "rho") == 0);
        const long long u = vtime_or_refused(r.drv, "u");
        CHECK(u != 0);
    }
    SUBCASE("a consumer of a module field is served at 0 by the moments-only pass") {
        ProbeRig p;
        sm::Driver& d = p.r.drv;
        std::vector<std::uint64_t> times;
        sm::Consumer c;
        c.name = "probe";
        c.fields = {"probe_scalar", "probe_array"};
        c.start = 0;
        c.every = 0;
        c.on_sample = [&](sm::Driver& dd, std::uint64_t t) {
            times.push_back(t);
            CHECK(vtime(dd, "probe_array") == 0);
        };
        d.add_consumer(c);
        d.setup();
        d.run(2);
        CHECK(times == std::vector<std::uint64_t>{0});
        CHECK(d.finish().writing_steps == 0);
    }
}
