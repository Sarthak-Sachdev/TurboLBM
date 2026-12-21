#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "force/m16_rig.hpp"

using namespace turbolbm_m16;

namespace {

struct Lat {
    const char* name;
    std::array<std::uint32_t, 3> box;
};

std::size_t nonzero_words(const std::vector<std::byte>& raw) {
    REQUIRE(raw.size() % 4 == 0);
    std::size_t n = 0;
    for (std::size_t i = 0; i < raw.size() / 4; ++i) {
        std::uint32_t w = 0;
        std::memcpy(&w, raw.data() + 4 * i, 4);
        n += (w & 0x7fffffffu) != 0u ? 1u : 0u;
    }
    return n;
}

State rest_state(const Lat& l) {
    State s = make_state(l.name, l.box, 0.20, 0.0);
    std::fill(s.rho.begin(), s.rho.end(), 1.0f);
    std::fill(s.u.begin(), s.u.end(), 0.0f);
    std::fill(s.field.begin(), s.field.end(), 0.0f);
    return s;
}

}

TEST_CASE("rest state with a zero force field: every population is zero, u = 0 and rho = 1 at the updated cells, no warning") {
    const std::vector<Lat> lats = {{"d2q9", {24, 20, 1}}, {"d3q15", {12, 10, 8}}, {"d3q19", {12, 10, 8}}, {"d3q27", {12, 10, 8}}};
    for (const Lat& l : lats) {
        const turbolbm::Lattice& lat = turbolbm::lattice(l.name);
        for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
            INFO("lattice " << l.name << " mode " << (mode == md::WallMode::one_step ? "one_step" : "implicit"));
            State s = rest_state(l);
            const std::size_t N = s.N;
            std::size_t n_wall = 0, first_fluid = N;
            for (std::size_t n = 0; n < N; ++n) {
                n_wall += s.kind[n] == K::wall ? 1u : 0u;
                if (s.kind[n] == K::fluid && first_fluid == N) first_fluid = n;
            }
            REQUIRE(n_wall > N / 10);
            REQUIRE(first_fluid < N);

            Spec spec;
            spec.lattice = l.name;
            spec.box = l.box;
            spec.mode = mode;
            spec.body_force = {0.0, 0.0, 0.0};
            Rig r(spec);
            load(r, s);
            r.drv.setup();
            CHECK(r.drv.warnings().empty());
            CHECK(nonzero_words(r.drv.read_field("f")) == 0);
            const auto check_fields = [&](const char* when) {
                INFO(when);
                const std::vector<float> rho = floats(r.drv.read_field("rho")), u = floats(r.drv.read_field("u"));
                REQUIRE(rho.size() == N);
                REQUIRE(u.size() == static_cast<std::size_t>(lat.dim) * N);
                std::size_t bad_rho = 0, bad_u = 0;
                for (std::size_t n = 0; n < N; ++n) {
                    if (!s.updated(n)) continue;
                    bad_rho += rho[n] != 1.0f ? 1u : 0u;
                    for (int a = 0; a < lat.dim; ++a) bad_u += u[static_cast<std::size_t>(a) * N + n] != 0.0f ? 1u : 0u;
                }
                CHECK(bad_rho == 0);
                CHECK(bad_u == 0);
            };
            check_fields("after setup");
            r.drv.run(1, "writing");
            CHECK(nonzero_words(r.drv.read_field("f")) == 0);
            check_fields("after one writing step");
            CHECK(r.drv.warnings().empty());

            s.field[first_fluid] = 1e-3f;
            load(r, s);
            r.drv.setup();
            const std::size_t nz = nonzero_words(r.drv.read_field("f"));
            MESSAGE(l.name << " negative control: " << nz << " non-zero population words with one force cell");
            CHECK(nz > 0);
        }
    }
}
