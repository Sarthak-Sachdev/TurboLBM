#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "m12b_rig.hpp"

using namespace turbolbm_m12b;

namespace {

sm::Consumer rho_u_consumer(std::uint64_t start, std::uint64_t every, std::vector<std::uint64_t>& ts, std::vector<long long>& valid) {
    sm::Consumer c;
    c.name = "probe";
    c.fields = {"rho", "u"};
    c.start = start;
    c.every = every;
    c.on_sample = [&ts, &valid](sm::Driver& d, std::uint64_t t) {
        ts.push_back(t);
        valid.push_back(vtime(d, "rho"));
    };
    return c;
}

}

TEST_CASE("writing only on sampled steps") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();

    Rig a(reg, cfg);
    std::vector<std::uint64_t> ts;
    std::vector<long long> valid;
    a.drv.add_consumer(rho_u_consumer(1, 5, ts, valid));
    a.drv.setup();
    a.drv.run(12);
    const sm::RunStats st = a.drv.finish();

    CHECK(ts == std::vector<std::uint64_t>{1, 6, 11});
    CHECK(valid == std::vector<long long>{1, 6, 11});
    CHECK(st.writing_steps == 3);
    CHECK(st.steps == 12);
    CHECK(st.moments_passes == 0);
    CHECK(a.drv.step() == 12);

    Rig b(reg, cfg);
    b.drv.setup();
    b.drv.run(12, "lean");
    const std::vector<std::byte> fa = a.drv.read_field("f");
    const std::vector<std::byte> fb = b.drv.read_field("f");
    CHECK(nonzero(fa) > 0);
    CHECK(differing(fa, fb) == 0);
}

TEST_CASE("end of run") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();

    Rig a(reg, cfg);
    std::vector<std::uint64_t> ts;
    std::vector<long long> valid;
    a.drv.add_consumer(rho_u_consumer(10, 0, ts, valid));
    a.drv.setup();
    (void)a.drv.finish();
    a.drv.run(10);
    const sm::RunStats st = a.drv.finish();
    CHECK(st.moments_passes == 1);
    CHECK(st.writing_steps == 0);
    CHECK(ts == std::vector<std::uint64_t>{10});
    CHECK(valid == std::vector<long long>{10});
    CHECK(vtime(a.drv, "rho") == 10);
    CHECK(vtime(a.drv, "u") == 10);
    const std::vector<std::byte> rho_a = a.drv.read_field("rho");
    const std::vector<std::byte> u_a = a.drv.read_field("u");

    Rig b(reg, cfg);
    b.drv.setup();
    b.drv.run(10, "lean");
    b.drv.run(1, "writing");
    const std::vector<std::byte> rho_b = b.drv.read_field("rho");
    const std::vector<std::byte> u_b = b.drv.read_field("u");
    CHECK(differing(rho_a, rho_b) == 0);
    CHECK(differing(u_a, u_b) == 0);

    a.drv.run(5);
    const sm::RunStats st2 = a.drv.finish();
    CHECK(st2.writing_steps == 0);
    CHECK(st2.moments_passes == 0);
    CHECK(st2.steps == 5);
    CHECK(ts == std::vector<std::uint64_t>{10});
}

namespace {

struct Transfers {
    std::uint64_t to_device, to_host, copies, maps, map_bytes;
};
Transfers transfers(be::Device& dev) {
    const be::TransferStats s = dev.transfer_stats();
    return {s.to_device_bytes, s.to_host_bytes, s.copies_bytes, s.maps, s.map_bytes};
}
bool same(const Transfers& a, const Transfers& b) {
    return a.to_device == b.to_device && a.to_host == b.to_host && a.copies == b.copies && a.maps == b.maps && a.map_bytes == b.map_bytes;
}

}

TEST_CASE("no transfer without a reader") {
    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = turbolbm_m09b::core_config({32, 32, 32}, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, false);

    {
        Rig r(reg, cfg, Sched::computed, false);
        r.drv.setup();
        (void)r.drv.finish();
        const Transfers before = transfers(dev);
        r.drv.run(2000);
        const sm::RunStats st = r.drv.finish();
        CHECK(same(before, transfers(dev)));
        CHECK(st.steps == 2000);
        CHECK(st.writing_steps == 0);
        CHECK(st.moments_passes == 0);
    }
    {
        Rig r(reg, cfg, Sched::computed, false);
        sm::Consumer c;
        c.name = "rho_every_100";
        c.fields = {"rho"};
        c.start = 1;
        c.every = 100;
        r.drv.add_consumer(c);
        r.drv.setup();
        (void)r.drv.finish();
        const Transfers before = transfers(dev);
        r.drv.run(2000);
        const sm::RunStats st = r.drv.finish();
        CHECK(same(before, transfers(dev)));
        CHECK(st.steps == 2000);
        CHECK(st.writing_steps == 20);
        CHECK(st.moments_passes == 0);
    }
}

TEST_CASE("host fraction with a consumer every 100 steps: 128^3 on a GPU") {
    be::Device& dev = be::test_device();
    if (dev.info().is_cpu) {
        MESSAGE("skipped on a CPU device: " << dev.info().name);
        return;
    }
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = turbolbm_m09b::core_config({128, 128, 128}, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, false);
    Rig r(reg, cfg, Sched::computed, false);
    r.drv.setup();
    r.drv.run(5);
    (void)r.drv.finish();

    sm::Consumer c;
    c.name = "rho_every_100";
    c.fields = {"rho"};
    c.start = r.drv.step() + 1;
    c.every = 100;
    r.drv.add_consumer(c);
    r.drv.run(2000);
    const sm::RunStats st = r.drv.finish();
    CHECK(st.steps == 2000);
    CHECK(st.writing_steps == 20);
    MESSAGE("host fraction " << st.host_fraction() << " (limit 0.10 of ARCH-24)");

    turbolbm_m08::Csv csv({"steps", "writing_steps", "wall_seconds", "host_seconds", "wait_seconds", "host_fraction", "mlups"});
    csv.row({static_cast<double>(st.steps), static_cast<double>(st.writing_steps), st.wall_seconds, st.host_seconds, st.wait_seconds, st.host_fraction(), st.mlups()});
    csv.write(turbolbm_m08::output_dir("sim_consumer_host_fraction") / "host_fraction.csv");
}
