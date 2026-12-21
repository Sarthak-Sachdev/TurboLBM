#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "../force/m16_rig.hpp"
#include "pressure_rig.hpp"

using namespace turbolbm_m17d;

TEST_CASE("pressure boundary with a body force and no u output: the payload starts from the uploaded u, not the prepared one; after a writing step it holds the corrected velocity") {
    turbolbm_m16::Spec spec;
    spec.lattice = "d2q9";
    spec.box = {24, 20, 1};
    spec.stat = false;
    spec.extra = {"boundary.pressure"};
    spec.body_force = {1e-3, -2e-3, 0.0};
    spec.derived = {"rho"};
    turbolbm_m16::Rig rig(spec);

    m13::HostState hs = m13::make_state(m13::lat_spec("d2q9"), m13::Fractions{0.15, 0.0, 0.05, 0.0, false});
    pressure_densities(hs);
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    const std::vector<std::uint64_t> list = outlet_list(hs);
    const std::size_t E = list.size();
    REQUIRE(E > 0);
    {
        const md::BitGroup* kind = rig.built.registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        turbolbm_m09b::State st(N);
        for (std::size_t n = 0; n < N; ++n) st.celltype[n] = kind->code(m13::kind_name(hs.kind[n]));
        st.rho = hs.rho;
        st.u.assign(hs.u.begin(), hs.u.begin() + static_cast<std::ptrdiff_t>(2 * N));
        turbolbm_m09b::load_state(rig.drv, rig.built, st);
    }
    rig.drv.setup();

    const std::vector<float> start = turbolbm_m09b::floats_of(rig.drv.read_field("outlet_u_prev"));
    REQUIRE(start.size() == 3 * E);
    const std::vector<float> u0 = initial_payload(hs, list);
    CHECK(m13::differing(start, u0) == 0);
    const std::array<float, 3> F = {static_cast<float>(1e-3), static_cast<float>(-2e-3), 0.0f};
    std::size_t differs_prepared = 0;
    for (std::size_t e = 0; e < E; ++e) {
        const float rho = hs.rho[static_cast<std::size_t>(list[e])];
        for (int a = 0; a < 2; ++a) {
            const float two_rho = 2.0f * rho;
            const float shift = F[static_cast<std::size_t>(a)] / two_rho;
            const float prepared = u0[static_cast<std::size_t>(a) * E + e] - shift;
            differs_prepared += m17c::bits(prepared) != m17c::bits(start[static_cast<std::size_t>(a) * E + e]) ? 1u : 0u;
        }
    }
    MESSAGE("listed cells " << E << ", payload components that differ from u - F / (2 rho): " << differs_prepared << " of " << 2 * E);
    CHECK(differs_prepared > 0);

    const std::vector<float> incoming0 = rig.drv.incoming("f");
    rig.drv.run(1, "writing");
    const Expected step0 = mirror_step(hs, list, u0, incoming0, false, false, F, false);
    const std::vector<float> payload = turbolbm_m09b::floats_of(rig.drv.read_field("outlet_u_prev"));
    const std::vector<float> rho1 = turbolbm_m09b::floats_of(rig.drv.read_field("rho"));
    REQUIRE(payload.size() == 3 * E);
    REQUIRE(rho1.size() == N);
    std::size_t bad = 0, bad_rho = 0, zero_z = 0;
    for (std::size_t e = 0; e < E; ++e) {
        const std::size_t n = static_cast<std::size_t>(list[e]);
        bad_rho += m17c::bits(rho1[n]) != m17c::bits(step0.rho[n]) ? 1u : 0u;
        for (int a = 0; a < 2; ++a) {
            const std::size_t at = static_cast<std::size_t>(a) * N + n;
            bad += !m17c::same_velocity(payload[static_cast<std::size_t>(a) * E + e], step0.u[at], step0.d_term[at], step0.e_term[at]) ? 1u : 0u;
        }
        zero_z += payload[2 * E + e] != 0.0f ? 1u : 0u;
    }
    MESSAGE("after one writing step: " << bad << " payload components differ from the corrected velocity, " << bad_rho << " rho differ, " << zero_z << " non-zero z components");
    CHECK(bad == 0);
    CHECK(bad_rho == 0);
    CHECK(zero_z == 0);
}
