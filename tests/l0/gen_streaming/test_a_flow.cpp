#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../../common/npz.hpp"
#include "model/gen_streaming/addressing.hpp"
#include "model/gen_streaming/slot_tables.hpp"
#include "test_a_support.hpp"

using namespace turbolbm::model;
using namespace turbolbm::test_a;

namespace {

constexpr int kQ = 19;

struct Flow {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    BlockGeometry g = block({6, 5, 4});
    std::uint64_t N = 0;
    WallMode mode = WallMode::one_step;
    std::vector<std::uint8_t> kind;
    std::vector<std::uint8_t> tag;

    explicit Flow(const turbolbm::test::Npz& npz) {
        N = g.cells_padded();
        const auto dims = npz.at("dims").as<std::int32_t>();
        REQUIRE(dims.size() == 3);
        const auto padded = g.padded();
        for (int a = 0; a < 3; ++a) REQUIRE(dims[static_cast<std::size_t>(a)] == static_cast<std::int32_t>(padded[static_cast<std::size_t>(a)]));
        const std::string m = npz.at("mode").str();
        REQUIRE((m == "one_step" || m == "implicit"));
        mode = m == "one_step" ? WallMode::one_step : WallMode::implicit;
        kind = npz.at("kind").as<std::uint8_t>();
        REQUIRE(kind.size() == N);
        tag.assign(N, 0);
        for (std::uint64_t n = 0; n < N; ++n) {
            if (kind[n] != 0) continue;
            for (int k = 1; k < kQ; ++k)
                if (wall(neighbour_index(g, lat, n, k))) tag[n] = 1;
        }
    }

    bool wall(std::uint64_t m) const { return kind[m] != 0; }

    void step(std::vector<float>& A, unsigned p, bool ascending, bool use_tag) const {
        for (std::uint64_t i = 0; i < N; ++i) {
            const std::uint64_t n = ascending ? i : N - 1 - i;
            if (kind[n] != 0) continue;
            std::array<float, kQ> pop{};
            for (int k = 0; k < kQ; ++k) pop[k] = A[load_address(g, lat, n, k, p)];
            for (int k = 0; k < kQ; ++k) {
                const bool target_wall = k > 0 && use_tag && tag[n] != 0 && wall(neighbour_index(g, lat, n, k));
                A[store_address(g, lat, mode, n, k, p, target_wall)] = pop[k];
            }
        }
    }

    std::vector<float> incoming(const std::vector<float>& A, unsigned p) const {
        std::vector<float> G(static_cast<std::size_t>(kQ) * N, 0.0f);
        for (std::uint64_t n = 0; n < N; ++n) {
            if (kind[n] != 0) continue;
            for (int k = 0; k < kQ; ++k) G[k * N + n] = A[load_address(g, lat, n, k, p)];
        }
        return G;
    }

    std::vector<float> outgoing(const std::vector<float>& A, unsigned p) const {
        std::vector<float> G(static_cast<std::size_t>(kQ) * N, 0.0f);
        for (std::uint64_t n = 0; n < N; ++n) {
            if (kind[n] != 0) continue;
            for (int k = 0; k < kQ; ++k) {
                const bool target_wall = k > 0 && wall(neighbour_index(g, lat, n, k));
                G[k * N + n] = A[outgoing_address(g, lat, mode, n, k, p, target_wall)];
            }
        }
        return G;
    }
};

std::size_t differing(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++d;
    return d;
}

void run_case(const std::string& name) {
    INFO("case " << name);
    const turbolbm::test::Npz npz(TURBOLBM_SOURCE_DIR "/tests/oracles/streaming_d3q19_" + name + ".npz");
    const Flow f(npz);
    const std::size_t total = static_cast<std::size_t>(kQ) * f.N;

    const auto wall_adjacent = npz.at("wall_adjacent").as<std::uint8_t>();
    CHECK(wall_adjacent == f.tag);

    for (const bool ascending : {true, false}) {
        INFO("ascending order: " << ascending);

        std::vector<float> A = npz.at("raw_init").as<float>();
        REQUIRE(A.size() == total);
        for (unsigned t = 0; t <= 3; ++t) {
            const std::string ts = std::to_string(t);
            CHECK(differing(f.incoming(A, t % 2), npz.at("incoming_t" + ts).as<float>()) == 0);
            if (t >= 1) CHECK(differing(f.outgoing(A, t % 2), npz.at("outgoing_t" + ts).as<float>()) == 0);
            if (t == 3) break;
            f.step(A, t % 2, ascending, true);
            CHECK(differing(A, npz.at("raw_init_t" + std::to_string(t + 1)).as<float>()) == 0);
        }

        std::vector<float> F = npz.at("raw_fill").as<float>();
        REQUIRE(F.size() == total);
        for (unsigned t = 0; t < 3; ++t) {
            f.step(F, t % 2, ascending, true);
            CHECK(differing(F, npz.at("raw_fill_t" + std::to_string(t + 1)).as<float>()) == 0);
        }
    }

    {
        const std::vector<float> init = npz.at("raw_init").as<float>();
        std::vector<float> B = init;
        for (std::uint64_t n = 0; n < f.N; ++n) {
            if (f.kind[n] != 0) continue;
            for (int k = 0; k < kQ; ++k) {
                const bool target_wall = k > 0 && f.wall(neighbour_index(f.g, f.lat, n, k));
                B[store_address(f.g, f.lat, f.mode, n, k, 0, target_wall)] = init[load_address(f.g, f.lat, n, k, 0)];
            }
        }
        CHECK(differing(B, npz.at("raw_init_t1").as<float>()) == 0);
    }

    if (npz.has("raw_init_t1_notag")) {
        std::vector<float> A = npz.at("raw_init").as<float>();
        f.step(A, 0, true, false);
        CHECK(differing(A, npz.at("raw_init_t1_notag").as<float>()) == 0);
        CHECK(differing(A, npz.at("raw_init_t1").as<float>()) == 320);
    }
}

}

TEST_CASE("host flow equals the oracle: periodic, no walls, one_step") { run_case("periodic_nowall_one_step"); }
TEST_CASE("host flow equals the oracle: periodic, no walls, implicit") { run_case("periodic_nowall_implicit"); }
TEST_CASE("host flow equals the oracle: periodic, walls, one_step") { run_case("periodic_walls_one_step"); }
TEST_CASE("host flow equals the oracle: periodic, walls, implicit") { run_case("periodic_walls_implicit"); }
