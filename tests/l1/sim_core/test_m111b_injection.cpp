#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "sim_core/m111b_rig.hpp"

using namespace turbolbm_m111b;

TEST_CASE("injected faults on request: check_health against the host mirror, every storage format, reduce_work_group 256, 64 and 1") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (const Program& p : programs()) {
        INFO("program " << p.label);
        Prog prog(flow_config(p));
        const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec(p.lattice));
        const std::size_t N = static_cast<std::size_t>(hs.n_cells), q = static_cast<std::size_t>(hs.L->q);
        const std::vector<std::size_t> upd = updated_cells(hs);
        REQUIRE(upd.size() > 100);
        REQUIRE(upd.size() < N);
        const std::size_t c1 = upd[upd.size() / 4], c2 = upd[upd.size() / 2], c3 = upd[upd.size() * 3 / 4];
        REQUIRE(c1 < c2);
        REQUIRE(c2 < c3);
        const std::size_t diag = diagonal_direction(*hs.L);
        const std::size_t axis = 1;
        REQUIRE(hs.L->c[axis][0] == 1);
        REQUIRE(hs.L->c[axis][1] == 0);

        for (const std::uint32_t L : {256u, 64u, 1u}) {
            INFO("reduce_work_group " << L);
            std::unique_ptr<sm::Driver> drv = prog.driver(options(0, kDefaultLimit, L));
            prog.load(*drv, hs);
            drv->setup();
            drv->run(5, "lean");
            drv->finish();
            const std::vector<float> base = drv->incoming("f");
            REQUIRE(base.size() == q * N);

            {
                const sm::HealthReport r = drv->check_health();
                expect_report(r, mirror_of(hs, base, kDefaultLimit), 5u);
                CHECK(r.ok());
                CHECK(r.invalid == 0u);
                CHECK(r.fast == 0u);
                CHECK_FALSE(r.first_invalid.has_value());
                CHECK_FALSE(r.first_fast.has_value());
                CHECK(r.max_speed > 0.0);
                CHECK(r.max_speed < 0.1);
            }

            const auto inject = [&](const char* name, const auto& modify, const auto& expect) {
                INFO("case " << name);
                std::vector<float> v = base;
                modify(v);
                drv->write_incoming("f", v);
                const sm::HealthReport r = drv->check_health();
                expect_report(r, mirror_of(hs, drv->incoming("f"), kDefaultLimit), 5u);
                expect(r);
            };
            const auto at = [&](std::size_t k, std::size_t n) { return k * N + n; };
            const auto none = [](const sm::HealthReport&) {};

            const auto one_invalid = [&](const sm::HealthReport& r) {
                CHECK(r.invalid == 1u);
                CHECK(r.fast == 0u);
                CHECK(r.first_invalid == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c1)));
                CHECK_FALSE(r.first_fast.has_value());
                CHECK_FALSE(r.ok());
            };
            inject("NaN in population 3", [&](std::vector<float>& v) { v[at(3, c1)] = nan; }, one_invalid);
            inject("+inf in population 3", [&](std::vector<float>& v) { v[at(3, c1)] = inf; }, one_invalid);
            inject("-inf in population 3", [&](std::vector<float>& v) { v[at(3, c1)] = -inf; }, one_invalid);
            inject("2.0 in population 3 (f32 kept, f16s inf, f16c 0x1.ffep0)", [&](std::vector<float>& v) { v[at(3, c1)] = 2.0f; }, one_invalid);
            inject("-2.0 in population 3", [&](std::vector<float>& v) { v[at(3, c1)] = -2.0f; }, one_invalid);
            inject("2 - 2^-11 itself in population 3 (not below the bound)", [&](std::vector<float>& v) { v[at(3, c1)] = kPopBound; }, one_invalid);
            inject("-(2 - 2^-11) in population 3", [&](std::vector<float>& v) { v[at(3, c1)] = -kPopBound; }, one_invalid);
            const auto valid = [&](const sm::HealthReport& r) {
                CHECK(r.invalid == 0u);
                CHECK(r.fast == 0u);
                CHECK(r.ok());
            };
            inject("1.9 in population 0 (valid: below the bound, rho 2.9, speed small)", [&](std::vector<float>& v) { v[at(0, c1)] = 1.9f; }, valid);
            inject("0x1.ffcp0 in population 0 (the largest valid magnitude of every format)", [&](std::vector<float>& v) { v[at(0, c1)] = 0x1.ffcp0f; }, valid);

            const auto rho_bad = [&](const sm::HealthReport& r) {
                CHECK(r.invalid == 1u);
                CHECK(r.fast == 0u);
                CHECK(r.first_invalid == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c2)));
            };
            inject("g0 = -1.5 in a resting cell (rho -0.5)", [&](std::vector<float>& v) { rest_cell(v, hs, c2); v[at(0, c2)] = -1.5f; }, rho_bad);
            inject("g0 = -1 in a resting cell (rho exactly 0)", [&](std::vector<float>& v) { rest_cell(v, hs, c2); v[at(0, c2)] = -1.0f; }, rho_bad);
            inject("g0 = -0.5 in a resting cell (rho 0.5: valid)", [&](std::vector<float>& v) { rest_cell(v, hs, c2); v[at(0, c2)] = -0.5f; }, valid);

            const auto fast_c2 = [&](const sm::HealthReport& r) {
                CHECK(r.invalid == 0u);
                CHECK(r.fast == 1u);
                CHECK(r.first_fast == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c2)));
                CHECK_FALSE(r.first_invalid.has_value());
                CHECK_FALSE(r.ok());
                CHECK(r.max_speed == std::sqrt(0.5));
            };
            inject("diagonal population 1.0 in a resting cell", [&](std::vector<float>& v) { rest_cell(v, hs, c2); v[at(diag, c2)] = 1.0f; }, fast_c2);
            inject("population 1.3 along +x in a resting cell (|u| 0.5652: not fast)", [&](std::vector<float>& v) { rest_cell(v, hs, c2); v[at(axis, c2)] = 1.3f; }, valid);
            inject("population 1.4 along +x in a resting cell (|u| 0.5833: fast)", [&](std::vector<float>& v) { rest_cell(v, hs, c2); v[at(axis, c2)] = 1.4f; }, [&](const sm::HealthReport& r) {
                CHECK(r.invalid == 0u);
                CHECK(r.fast == 1u);
                CHECK(r.first_fast == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c2)));
                CHECK(r.max_speed > 0.58);
                CHECK(r.max_speed < 0.59);
            });
            inject("diagonal population 2.5 in a resting cell (invalid, not fast, speed not counted)", [&](std::vector<float>& v) { rest_cell(v, hs, c2); v[at(diag, c2)] = 2.5f; }, [&](const sm::HealthReport& r) {
                CHECK(r.invalid == 1u);
                CHECK(r.fast == 0u);
                CHECK(r.first_invalid == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c2)));
                CHECK(r.max_speed < 0.1);
            });

            inject("two invalid cells (NaN at the higher, +inf at the lower)", [&](std::vector<float>& v) { v[at(3, c3)] = nan; v[at(5, c1)] = inf; }, [&](const sm::HealthReport& r) {
                CHECK(r.invalid == 2u);
                CHECK(r.fast == 0u);
                CHECK(r.first_invalid == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c1)));
            });
            inject("three invalid cells", [&](std::vector<float>& v) { v[at(2, c3)] = 3.0f; v[at(1, c2)] = nan; v[at(4, c1)] = -inf; }, [&](const sm::HealthReport& r) {
                CHECK(r.invalid == 3u);
                CHECK(r.first_invalid == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c1)));
            });
            inject("two fast cells", [&](std::vector<float>& v) {
                rest_cell(v, hs, c3);
                v[at(diag, c3)] = 1.0f;
                rest_cell(v, hs, c1);
                v[at(diag, c1)] = 1.0f;
            }, [&](const sm::HealthReport& r) {
                CHECK(r.invalid == 0u);
                CHECK(r.fast == 2u);
                CHECK(r.first_fast == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c1)));
                CHECK(r.max_speed == std::sqrt(0.5));
            });
            inject("one fast cell (lower) and one invalid cell (higher): the counts are separate", [&](std::vector<float>& v) {
                rest_cell(v, hs, c1);
                v[at(diag, c1)] = 1.0f;
                v[at(3, c3)] = nan;
            }, [&](const sm::HealthReport& r) {
                CHECK(r.invalid == 1u);
                CHECK(r.fast == 1u);
                CHECK(r.first_invalid == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c3)));
                CHECK(r.first_fast == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, c1)));
            });
            inject("every updated cell invalid: the count is the number of updated cells", [&](std::vector<float>& v) {
                for (const std::size_t n : upd) v[at(3, n)] = nan;
            }, [&](const sm::HealthReport& r) {
                CHECK(r.invalid == upd.size());
                CHECK(r.fast == 0u);
                CHECK(r.first_invalid == std::optional<std::array<std::uint32_t, 3>>(coords_of(hs, upd.front())));
                CHECK(r.max_speed == 0.0);
            });
            inject("the base view again: ok", [&](std::vector<float>&) {}, none);
            {
                const sm::HealthReport r = drv->check_health();
                CHECK(r.ok());
            }
        }
    }
}
