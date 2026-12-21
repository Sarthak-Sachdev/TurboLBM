#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "m12b_rig.hpp"

using namespace turbolbm_m12b;

TEST_CASE("strict read") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();

    Rig r(reg, cfg, Sched::computed, true, sm::ReadPolicy::strict);
    r.drv.setup();
    r.drv.run(20, "lean");
    CHECK(r.drv.step() == 20);

    try {
        (void)r.drv.read("rho");
        FAIL("read(rho) did not throw under the strict policy");
    } catch (const turbolbm::Error& e) {
        CHECK((e.kind() == turbolbm::ErrorKind::InvalidArgument));
        const std::string what = e.what();
        CHECK(contains(what, "rho"));
        CHECK(contains(what, "20"));
    }
    CHECK(vtime(r.drv, "rho") != 20);
    CHECK(vtime(r.drv, "u") != 20);
    CHECK(r.drv.step() == 20);
    CHECK(r.drv.finish().moments_passes == 0);

    const std::vector<std::byte> ct = r.drv.read("celltype");
    CHECK(differing(ct, r.drv.read_field("celltype")) == 0);
    const std::size_t w = md::elem_bytes(r.built.registry.celltypes.elem());
    constexpr std::size_t n_cells = 16u * 16u * 16u;
    REQUIRE(ct.size() == n_cells * w);
    const State s = random_walled_16(r.built);
    const std::uint32_t wall = turbolbm_m09b::wall_code(r.built);
    std::size_t walls = 0;
    for (std::size_t n = 0; n < n_cells; ++n) {
        std::uint32_t word = 0;
        std::memcpy(&word, &ct[n * w], w);
        if (s.celltype[n] != 0u) {
            ++walls;
            CHECK((word & wall) == wall);
        }
    }
    CHECK(walls > 0);
}

TEST_CASE("automatic read equals the writing step") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    struct Case { md::Elem storage; md::WallMode wall; };
    const Case cases[] = {{md::Elem::f32, md::WallMode::one_step}, {md::Elem::f32, md::WallMode::implicit},
                          {md::Elem::f16s, md::WallMode::one_step}, {md::Elem::f16s, md::WallMode::implicit}};
    for (const Case& c : cases) {
        INFO("storage " << (c.storage == md::Elem::f32 ? "f32" : "f16s software") << ", wall mode " << (c.wall == md::WallMode::one_step ? "one_step" : "implicit"));
        const md::ModelConfig cfg = config16(c.storage, c.wall);

        Rig a(reg, cfg);
        a.drv.setup();
        a.drv.run(20, "lean");
        const std::vector<std::byte> rho_a = a.drv.read("rho");
        const std::vector<std::byte> u_a = a.drv.read("u");
        const sm::RunStats st = a.drv.finish();
        CHECK(st.moments_passes == 1);
        CHECK(vtime(a.drv, "rho") == 20);
        CHECK(vtime(a.drv, "u") == 20);
        CHECK(a.drv.step() == 20);
        const std::vector<std::byte> rho_a2 = a.drv.read("rho");
        const sm::RunStats st2 = a.drv.finish();
        CHECK(st2.moments_passes == 0);
        CHECK(differing(rho_a, rho_a2) == 0);

        Rig b(reg, cfg);
        b.drv.setup();
        b.drv.run(20, "lean");
        b.drv.run(1, "writing");
        const std::vector<std::byte> rho_b = b.drv.read_field("rho");
        const std::vector<std::byte> u_b = b.drv.read_field("u");
        CHECK(nonzero(rho_b) > 0);
        CHECK(nonzero(u_b) > 0);
        CHECK(differing(rho_a, rho_b) == 0);
        CHECK(differing(u_a, u_b) == 0);
    }
}

TEST_CASE("a read in the middle changes nothing") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();

    Rig a(reg, cfg);
    a.drv.setup();
    a.drv.run(10);
    const std::vector<std::byte> u_mid = a.drv.read("u");
    CHECK(nonzero(u_mid) > 0);
    CHECK(vtime(a.drv, "rho") == 10);
    CHECK(a.drv.step() == 10);
    a.drv.run(10);

    Rig b(reg, cfg);
    b.drv.setup();
    b.drv.run(20);

    CHECK(a.drv.step() == 20);
    CHECK(b.drv.step() == 20);
    const std::vector<std::byte> fa = a.drv.read_field("f");
    const std::vector<std::byte> fb = b.drv.read_field("f");
    CHECK(nonzero(fa) > 0);
    CHECK(differing(fa, fb) == 0);
    CHECK(differing(a.drv.read("rho"), b.drv.read("rho")) == 0);
    CHECK(differing(a.drv.read("u"), b.drv.read("u")) == 0);
}
