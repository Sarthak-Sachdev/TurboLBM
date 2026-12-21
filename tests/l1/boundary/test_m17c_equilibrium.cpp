#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "boundary_rig.hpp"

using namespace turbolbm_m17c;

namespace {

constexpr float kUOld[3] = {0.05f, -0.02f, 0.01f};
constexpr float kUNew[3] = {0.03f, 0.01f, 0.0f};

m13::HostState layer_state(const m13::LatSpec& lat, std::vector<std::size_t>& layer) {
    m13::HostState hs = m13::make_state(lat, m13::Fractions{0.15, 0.0, 0.0});
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    for (std::uint32_t z = 0; z < lat.box[2]; ++z)
        for (std::uint32_t y = 0; y < lat.box[1]; ++y) {
            const std::size_t n = static_cast<std::size_t>(hs.block.owned_index(0, y, z));
            hs.kind[n] = m13::Kind::equilibrium;
            hs.rho[n] = static_cast<float>(1.0 + 0.01 * std::sin(0.7 * static_cast<double>(y)));
            for (int a = 0; a < 3; ++a) hs.u[static_cast<std::size_t>(a) * N + n] = a < hs.L->dim ? kUOld[a] : 0.0f;
            layer.push_back(n);
        }
    return hs;
}

std::vector<std::uint32_t> expected_patterns(const turbolbm::Lattice& lat, md::Elem storage, float rho, const float u[3]) {
    float feq[27];
    equilibrium(lat, rho, u, feq);
    std::vector<std::uint32_t> p(static_cast<std::size_t>(lat.q));
    for (int k = 0; k < lat.q; ++k) p[static_cast<std::size_t>(k)] = encode(storage, feq[k]);
    return p;
}

std::size_t layer_mismatches(const m13::HostState& hs, md::WallMode mode, md::Elem storage, const std::vector<std::byte>& raw, unsigned parity,
                             const std::vector<std::size_t>& layer, const float u_layer[3]) {
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    const std::vector<std::uint32_t> got = m13::gather_inplace_outgoing(hs, mode, raw, m13::storage_bytes(storage), parity);
    std::size_t bad = 0;
    for (const std::size_t n : layer) {
        float u[3];
        for (int a = 0; a < 3; ++a) u[a] = a < hs.L->dim ? u_layer[a] : 0.0f;
        const std::vector<std::uint32_t> want = expected_patterns(*hs.L, storage, hs.rho[n], u);
        bool differs = false;
        for (int k = 0; k < hs.L->q; ++k) differs = differs || got[static_cast<std::size_t>(k) * N + n] != want[static_cast<std::size_t>(k)];
        bad += differs ? 1u : 0u;
    }
    return bad;
}

}

TEST_CASE("equilibrium layer with a body force: outgoing equals the encoded mirror equilibrium, rho and u stay, a changed u is picked up, u + F / (2 rho) is not the layer's") {
    for (const char* name : {"d2q9", "d3q19"})
        for (const md::Elem storage : {md::Elem::f32, md::Elem::f16s})
            for (const md::WallMode mode : wall_modes()) {
                const m13::LatSpec& lat = m13::lat_spec(name);
                m13::Row row{lat, m13::Coll::srt, storage, mode};
                row.eq = true;
                INFO("row: " << m13::label(row));
                std::vector<std::size_t> layer;
                m13::HostState hs = layer_state(lat, layer);
                const std::size_t N = static_cast<std::size_t>(hs.n_cells);
                REQUIRE(layer.size() == static_cast<std::size_t>(lat.box[1]) * lat.box[2]);

                m13::Side side(m13::config_of(row, "streaming.inplace"));
                side.load(hs);
                side.drv->setup();

                side.drv->run(1, "lean");
                CHECK(layer_mismatches(hs, mode, storage, side.drv->read_field("f"), 1u, layer, kUOld) == 0);

                side.drv->run(1, "writing");
                {
                    const std::vector<float> rho = turbolbm_m09b::floats_of(side.drv->read_field("rho")), u = turbolbm_m09b::floats_of(side.drv->read_field("u"));
                    REQUIRE(rho.size() == N);
                    REQUIRE(u.size() == static_cast<std::size_t>(hs.L->dim) * N);
                    std::size_t bad = 0;
                    for (const std::size_t n : layer) {
                        bool differs = bits(rho[n]) != bits(hs.rho[n]);
                        for (int a = 0; a < hs.L->dim; ++a) differs = differs || bits(u[static_cast<std::size_t>(a) * N + n]) != bits(hs.u[static_cast<std::size_t>(a) * N + n]);
                        bad += differs ? 1u : 0u;
                    }
                    CHECK(bad == 0);
                }
                CHECK(layer_mismatches(hs, mode, storage, side.drv->read_field("f"), 0u, layer, kUOld) == 0);

                {
                    std::vector<float> u = turbolbm_m09b::floats_of(side.drv->read_field("u"));
                    for (const std::size_t n : layer)
                        for (int a = 0; a < hs.L->dim; ++a) u[static_cast<std::size_t>(a) * N + n] = kUNew[a];
                    side.drv->write_field("u", turbolbm_m09b::bytes_of(u));
                }
                side.drv->run(1, "lean");
                CHECK(layer_mismatches(hs, mode, storage, side.drv->read_field("f"), 1u, layer, kUNew) == 0);

                const std::array<float, 3> F = force_floats(*hs.L);
                std::size_t same = 0;
                for (const std::size_t n : layer) {
                    float u_old[3], u_shift[3];
                    for (int a = 0; a < 3; ++a) u_old[a] = a < hs.L->dim ? kUOld[a] : 0.0f;
                    for (int a = 0; a < 3; ++a) {
                        const float two_rho = 2.0f * hs.rho[n];
                        const float e = F[static_cast<std::size_t>(a)] / two_rho;
                        u_shift[a] = u_old[a] + e;
                    }
                    const std::vector<std::uint32_t> a = expected_patterns(*hs.L, storage, hs.rho[n], u_old);
                    const std::vector<std::uint32_t> b = expected_patterns(*hs.L, storage, hs.rho[n], u_shift);
                    same += a == b ? 1u : 0u;
                }
                MESSAGE(m13::label(row) << ": negative control, layer cells where u + F / (2 rho) gives the same patterns: " << same << " of " << layer.size());
                CHECK(same == 0);
            }
}
