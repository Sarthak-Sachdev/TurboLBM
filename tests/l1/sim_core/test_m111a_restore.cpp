#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim_core/m111a_rig.hpp"
#include "sparse/m17a_rig.hpp"

using namespace turbolbm_m111a;

namespace {

const double kOmegaB = static_cast<double>(static_cast<float>(1.0 / 0.5005));

sm::RawState raw_of(const md::ModelConfig& cfg, float peak) {
    Rig a(cfg, {}, peak_state(peak));
    a.drv->setup();
    a.drv->run(5, "lean");
    return a.drv->raw_state();
}

std::vector<sm::Warning> concat(std::vector<sm::Warning> a, const std::vector<sm::Warning>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

sm::ParamTable table_of(std::vector<double> times, std::vector<std::vector<double>> values) { return sm::ParamTable{std::move(times), std::move(values)}; }

}

TEST_CASE("setup uses the largest speed: omega set after a setup at 0.2 adds rules (b) and (c) at the current step") {
    Rig r(restore_config(1.6), {}, peak_state(0.2f));
    r.drv->setup();
    REQUIRE(r.drv->warning_records().empty());
    r.drv->run(3, "lean");
    r.drv->set_parameter("omega", std::vector<double>{kOmegaB});
    CHECK(dump(r.drv->warning_records()) == dump(core29_records(static_cast<float>(kOmegaB), 0.2f, 3)));
    CHECK(r.drv->warning_records().size() == 2);
}

TEST_CASE("restore on a plain model: records replaced, restored step, largest speed from the state") {
    SUBCASE("the records are those of the restored state at the restored step") {
        const sm::RawState raw = raw_of(restore_config(1.25), 0.41f);
        REQUIRE(raw.step == 5u);
        Rig d(restore_config(1.25), {}, peak_state(0.45f));
        d.drv->setup();
        d.drv->run(2, "lean");
        REQUIRE(dump(d.drv->warning_records()) == dump(core29_records(1.25f, 0.45f, 0)));
        d.drv->restore(raw);
        CHECK(d.drv->step() == 5u);
        CHECK(dump(d.drv->warning_records()) == dump(core29_records(1.25f, 0.41f, 5)));
        CHECK(d.drv->warnings() == texts_of(d.drv->warning_records()));
    }
    SUBCASE("the largest speed is that of the restored state: records of the older state vanish, a later omega prints 0.2") {
        const sm::RawState raw = raw_of(restore_config(1.6), 0.2f);
        Rig d(restore_config(1.6), {}, peak_state(0.45f));
        d.drv->setup();
        d.drv->run(2, "lean");
        REQUIRE_FALSE(d.drv->warning_records().empty());
        d.drv->restore(raw);
        CHECK(d.drv->warning_records().empty());
        d.drv->set_parameter("omega", std::vector<double>{kOmegaB});
        CHECK(dump(d.drv->warning_records()) == dump(core29_records(static_cast<float>(kOmegaB), 0.2f, 5)));
    }
    SUBCASE("the strict policy is not applied at a restore") {
        const sm::RawState raw = raw_of(restore_config(1.6), 0.45f);
        Rig d(restore_config(1.6), strict_options(), peak_state(0.0f));
        d.drv->setup();
        REQUIRE(d.drv->warning_records().empty());
        CHECK_NOTHROW(d.drv->restore(raw));
        CHECK(dump(d.drv->warning_records()) == dump(core29_records(1.6f, 0.45f, 5)));
        CHECK_FALSE(d.drv->warning_records().empty());
    }
    SUBCASE("a restore into a driver that never ran setup()") {
        const sm::RawState raw = raw_of(restore_config(1.25), 0.41f);
        Rig d(restore_config(1.25), {}, peak_state(0.0f));
        d.drv->restore(raw);
        CHECK(d.drv->step() == 5u);
        const std::vector<sm::Warning> restored = core29_records(1.25f, 0.41f, 5);
        CHECK(dump(d.drv->warning_records()) == dump(restored));
        d.drv->set_parameter("omega", std::vector<double>{kOmegaB});
        CHECK(dump(d.drv->warning_records()) == dump(concat(restored, core29_records(static_cast<float>(kOmegaB), 0.41f, 5))));
    }
    SUBCASE("a refused restore leaves the records and the largest speed unchanged (payload size, field count)") {
        const sm::RawState raw = raw_of(restore_config(1.6), 0.2f);
        Rig d(restore_config(1.6), {}, peak_state(0.45f));
        d.drv->setup();
        d.drv->run(2, "lean");
        const std::string before = dump(d.drv->warning_records());
        REQUIRE_FALSE(before.empty());

        sm::RawState short_payload = raw;
        for (auto& f : short_payload.fields)
            if (!f.second.empty()) {
                f.second.pop_back();
                break;
            }
        const Thrown a = catch_error([&] { d.drv->restore(short_payload); });
        CHECK(a.thrown);
        CHECK(a.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(dump(d.drv->warning_records()) == before);

        sm::RawState fewer = raw;
        fewer.fields.pop_back();
        const Thrown b = catch_error([&] { d.drv->restore(fewer); });
        CHECK(b.thrown);
        CHECK(b.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(dump(d.drv->warning_records()) == before);

        d.drv->set_parameter("omega", std::vector<double>{kOmegaB});
        std::vector<sm::Warning> expected = d.drv->warning_records();
        REQUIRE(expected.size() >= 2);
        CHECK(expected.back().subject == "(b)");
        CHECK(expected.back().text == core29_records(static_cast<float>(kOmegaB), 0.45f, 2).front().text);
        CHECK(expected.back().step == 2u);
    }
}

TEST_CASE("restore on a model with a sparse field: the same, through the rebuilt lists") {
    namespace sp = turbolbm_m17a_l1;
    const std::array<std::uint32_t, 3> n = {8, 8, 1};
    const std::vector<sp::Geo> geos = sp::geometries("d2q9", n);
    const sp::Geo& geo = geos.front();
    const std::size_t cells = static_cast<std::size_t>(n[0]) * n[1] * n[2];
    const auto initial = [&](float peak) {
        sp::Initial s = sp::random_initial(cells, 2, 20261118);
        s.u[0] = peak;
        s.u[cells] = 0.0f;
        return s;
    };
    const auto raw_sparse = [&](float peak) {
        sp::SparseRig a("d2q9", n, false);
        a.load(geo, initial(peak));
        a.driver().setup();
        a.driver().run(5, "lean");
        return a.driver().raw_state();
    };
    const float omega = static_cast<float>(1.7);

    SUBCASE("records replaced, restored step") {
        const sm::RawState raw = raw_sparse(0.41f);
        REQUIRE(raw.step == 5u);
        sp::SparseRig d("d2q9", n, false);
        d.load(geo, initial(0.45f));
        d.driver().setup();
        d.driver().run(2, "lean");
        REQUIRE(dump(d.driver().warning_records()) == dump(core29_records(omega, 0.45f, 0)));
        REQUIRE_FALSE(d.driver().warning_records().empty());
        d.driver().restore(raw);
        CHECK(dump(d.driver().warning_records()) == dump(core29_records(omega, 0.41f, 5)));
    }
    SUBCASE("largest speed from the restored state, shown by a later omega") {
        const sm::RawState raw = raw_sparse(0.2f);
        sp::SparseRig d("d2q9", n, false);
        d.load(geo, initial(0.45f));
        d.driver().setup();
        REQUIRE_FALSE(d.driver().warning_records().empty());
        d.driver().restore(raw);
        CHECK(d.driver().warning_records().empty());
        d.driver().set_parameter("omega", std::vector<double>{kOmegaB});
        CHECK(dump(d.driver().warning_records()) == dump(core29_records(static_cast<float>(kOmegaB), 0.2f, 5)));
    }
    SUBCASE("a restore into a driver that never ran setup()") {
        const sm::RawState raw = raw_sparse(0.2f);
        sp::SparseRig d("d2q9", n, false);
        d.driver().restore(raw);
        CHECK(d.driver().step() == 5u);
        CHECK(d.driver().warning_records().empty());
        d.driver().set_parameter("omega", std::vector<double>{kOmegaB});
        CHECK(dump(d.driver().warning_records()) == dump(core29_records(static_cast<float>(kOmegaB), 0.2f, 5)));
    }
    SUBCASE("a refused restore (payload size, field count) leaves the records unchanged") {
        const sm::RawState raw = raw_sparse(0.2f);
        sp::SparseRig d("d2q9", n, false);
        d.load(geo, initial(0.45f));
        d.driver().setup();
        const std::string before = dump(d.driver().warning_records());
        REQUIRE_FALSE(before.empty());
        sm::RawState short_payload = raw;
        for (auto& f : short_payload.fields)
            if (!f.second.empty()) {
                f.second.pop_back();
                break;
            }
        const Thrown a = catch_error([&] { d.driver().restore(short_payload); });
        CHECK(a.thrown);
        CHECK(dump(d.driver().warning_records()) == before);
        sm::RawState fewer = raw;
        fewer.fields.pop_back();
        const Thrown b = catch_error([&] { d.driver().restore(fewer); });
        CHECK(b.thrown);
        CHECK(dump(d.driver().warning_records()) == before);
    }
}

TEST_CASE("a setup() refused by the strict policy leaves the records and the largest speed as they were") {
    SUBCASE("a first refused setup() leaves no records") {
        Rig r(restore_config(1.6), strict_options(), peak_state(0.45f));
        const Thrown t = catch_error([&] { r.drv->setup(); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::Configuration);
        CHECK(r.drv->warning_records().empty());
        CHECK(r.drv->warnings().empty());
    }
    SUBCASE("a second refused setup() keeps the records of a restore and the speed of its state") {
        const sm::RawState raw = raw_of(restore_config(1.6), 0.45f);
        Rig d(restore_config(1.6), strict_options(), peak_state(0.0f));
        d.drv->setup();
        d.drv->restore(raw);
        const std::string before = dump(d.drv->warning_records());
        REQUIRE_FALSE(before.empty());
        turbolbm_m09b::State s = peak_state(0.6f);
        turbolbm_m09b::load_state(*d.drv, d.built, s);
        const Thrown t = catch_error([&] { d.drv->setup(); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::Configuration);
        CHECK(dump(d.drv->warning_records()) == before);
        const Thrown u = catch_error([&] { d.drv->set_parameter("omega", std::vector<double>{kOmegaB}); });
        CHECK(u.thrown);
        CHECK(u.what == core29_records(static_cast<float>(kOmegaB), 0.45f, 5).front().text);
    }
    SUBCASE("a second refused setup() on a clean driver: the speed of the first setup stays") {
        Rig d(restore_config(1.6), strict_options(), peak_state(0.2f));
        d.drv->setup();
        REQUIRE(d.drv->warning_records().empty());
        d.drv->run(3, "lean");
        turbolbm_m09b::load_state(*d.drv, d.built, peak_state(0.45f));
        const Thrown t = catch_error([&] { d.drv->setup(); });
        CHECK(t.thrown);
        CHECK(d.drv->warning_records().empty());
        const Thrown u = catch_error([&] { d.drv->set_parameter("omega", std::vector<double>{kOmegaB}); });
        CHECK(u.thrown);
        CHECK(u.what == core29_records(static_cast<float>(kOmegaB), 0.2f, 0).front().text);
    }
}

TEST_CASE("(d) tables: the value at time 0 decides at setup(), the value at the restored time at a restore") {
    SUBCASE("setup: an omega table that is 1.25 at time 0 and 0.4 later gives rule (a) of tau 0.8 only") {
        Rig d(restore_config(1.6), {}, peak_state(0.45f));
        d.drv->set_parameter("omega", table_of({0.0, 5.0, 10.0}, {{1.25}, {0.4}, {0.4}}));
        d.drv->setup();
        CHECK(dump(d.drv->warning_records()) == dump(core29_records(1.25f, 0.45f, 0)));
    }
    SUBCASE("setup: a les_cs table of 0.35 at time 0 warns, one of 0.1 at time 0 is silent") {
        Rig d(restore_config(1.6), {}, peak_state(0.0f));
        d.drv->set_parameter("les_cs", table_of({0.0, 5.0}, {{0.35}, {0.1}}));
        d.drv->setup();
        REQUIRE(d.drv->warning_records().size() == 1);
        CHECK(d.drv->warning_records()[0].subject == "subgrid.smagorinsky.les_cs");
        CHECK(d.drv->warning_records()[0].text == "[CORE-29] parameter 'les_cs' of module 'subgrid.smagorinsky' = 0.35 lies outside the recommended range [0, 0.3]");
        Rig q(restore_config(1.6), {}, peak_state(0.0f));
        q.drv->set_parameter("les_cs", table_of({0.0, 5.0}, {{0.1}, {0.35}}));
        q.drv->setup();
        CHECK(q.drv->warning_records().empty());
    }
    SUBCASE("restore: the omega table is 0.4 at the restored time 5, so rules (a) and (d) of tau 2.5 are recorded at step 5") {
        const sm::RawState raw = raw_of(restore_config(1.25), 0.41f);
        Rig d(restore_config(1.6), {}, peak_state(0.0f));
        d.drv->set_parameter("omega", table_of({0.0, 5.0, 10.0}, {{1.25}, {0.4}, {0.4}}));
        d.drv->setup();
        REQUIRE(d.drv->warning_records().empty());
        d.drv->restore(raw);
        CHECK(dump(d.drv->warning_records()) == dump(core29_records(0.4f, 0.41f, 5)));
        CHECK(d.drv->warning_records().size() == 2);
    }
    SUBCASE("restore: the les_cs table is 0.35 at the restored time 5 (0.1 at time 0): the range warning is recorded at step 5") {
        const sm::RawState raw = raw_of(restore_config(1.6), 0.2f);
        Rig d(restore_config(1.6), {}, peak_state(0.0f));
        d.drv->set_parameter("les_cs", table_of({0.0, 5.0}, {{0.1}, {0.35}}));
        d.drv->setup();
        REQUIRE(d.drv->warning_records().empty());
        d.drv->restore(raw);
        const std::vector<sm::Warning> rec = d.drv->warning_records();
        REQUIRE(rec.size() == 1);
        CHECK(rec[0].subject == "subgrid.smagorinsky.les_cs");
        CHECK(rec[0].text == "[CORE-29] parameter 'les_cs' of module 'subgrid.smagorinsky' = 0.35 lies outside the recommended range [0, 0.3]");
        CHECK(rec[0].step == 5u);
    }
}
