#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "force/m16_rig.hpp"
#include "sim/scheduler/params.hpp"

using namespace turbolbm_m16;

namespace {

State plain_state(const Spec& spec) {
    State s;
    s.lattice = spec.lattice;
    s.box = spec.box;
    s.dim = turbolbm::lattice(spec.lattice).dim;
    s.N = static_cast<std::size_t>(spec.box[0]) * spec.box[1] * spec.box[2];
    s.kind.assign(s.N, K::fluid);
    s.rho.assign(s.N, 1.0f);
    s.u.assign(static_cast<std::size_t>(s.dim) * s.N, 0.0f);
    s.field.assign(3 * s.N, 0.0f);
    return s;
}

Spec base_spec(std::array<double, 3> body_force) {
    Spec spec;
    spec.lattice = "d2q9";
    spec.box = {8, 8, 1};
    spec.stat = false;
    spec.body_force = body_force;
    return spec;
}

const char* kWarning64 = "[CORE-11] force density: 0 < |f| < 1e-5 in 64 cell(s), first at (0, 0, 0)";

sm::ParamTable table_of(std::vector<double> times, std::vector<std::vector<double>> values) { return sm::ParamTable{std::move(times), std::move(values)}; }

}

TEST_CASE("warnings through the driver: a constant, a table, a value set before setup()") {
    SUBCASE("(i) a constant force below the bound: one warning with the count and the first cell") {
        const Spec spec = base_spec({5e-6, 0.0, 0.0});
        Rig r(spec);
        load(r, plain_state(spec));
        r.drv.setup();
        CHECK(r.drv.warnings() == std::vector<std::string>{kWarning64});
    }
    SUBCASE("(ii) a table that is zero at time 0: no warning (the values of time 0 are checked)") {
        const Spec spec = base_spec({0.0, 0.0, 0.0});
        Rig r(spec);
        load(r, plain_state(spec));
        r.drv.set_parameter("body_force", table_of({0.0, 10.0}, {{0.0, 0.0, 0.0}, {1e-3, 0.0, 0.0}}));
        r.drv.setup();
        CHECK(r.drv.warnings().empty());
    }
    SUBCASE("(iii) a default above the bound, then a value below it set before setup(): one warning") {
        const Spec spec = base_spec({1e-3, 0.0, 0.0});
        Rig r(spec);
        load(r, plain_state(spec));
        r.drv.set_parameter("body_force", std::vector<double>{2e-6, 0.0, 0.0});
        r.drv.setup();
        CHECK(r.drv.warnings() == std::vector<std::string>{kWarning64});
    }
    SUBCASE("a force at the bound or above, and the default zero: no warning") {
        for (const double fx : {1e-5 * 1.01, 1e-3, 0.0}) {
            INFO("fx " << fx);
            const Spec spec = base_spec({fx, 0.0, 0.0});
            Rig r(spec);
            load(r, plain_state(spec));
            r.drv.setup();
            CHECK(r.drv.warnings().empty());
        }
    }
}

TEST_CASE("CheckPolicy::strict: setup() throws the warning as a Configuration error and the step stays 0") {
    const Spec spec = base_spec({5e-6, 0.0, 0.0});
    sm::DriverOptions opts;
    opts.checks = sm::CheckPolicy::strict;
    Rig r(spec, false, opts);
    load(r, plain_state(spec));
    try {
        r.drv.setup();
        FAIL("setup() accepted a force density below 1e-5 under CheckPolicy::strict");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        CHECK(std::string(e.what()).rfind("[CORE-11]", 0) == 0);
    }
    CHECK(r.drv.step() == 0);
}

TEST_CASE("a z component of the uniform force on D2Q9 set at run time or in a table is refused, the old value is kept") {
    const Spec spec = base_spec({5e-6, 0.0, 0.0});
    Rig r(spec);
    load(r, plain_state(spec));
    const auto refused_core10 = [](const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        CHECK(std::string(e.what()).find("CORE-10") != std::string::npos);
        CHECK(std::string(e.what()).find("1e-06") != std::string::npos);
    };
    try {
        r.drv.set_parameter("body_force", std::vector<double>{1e-5, 0.0, 1e-6});
        FAIL("a constant with a z component was accepted");
    } catch (const turbolbm::Error& e) {
        refused_core10(e);
    }
    try {
        r.drv.set_parameter("body_force", table_of({0.0, 10.0}, {{5e-6, 0.0, 0.0}, {1e-5, 0.0, 1e-6}}));
        FAIL("a table with a z component in a point was accepted");
    } catch (const turbolbm::Error& e) {
        refused_core10(e);
    }
    r.drv.setup();
    CHECK(r.drv.warnings() == std::vector<std::string>{kWarning64});
    CHECK_NOTHROW(r.drv.set_parameter("body_force", std::vector<double>{2e-5, 0.0, 0.0}));
}

TEST_CASE("write_field of force_static between steps invalidates the derived fields; the next read launches one moments pass and changes u exactly where the field changed") {
    Spec spec = base_spec({1e-5, -2e-5, 0.0});
    spec.stat = true;
    Rig r(spec);
    State s = make_state("d2q9", spec.box, 0.0, 0.0);
    std::fill(s.rho.begin(), s.rho.end(), 1.0f);
    std::fill(s.u.begin(), s.u.end(), 0.0f);
    load(r, s);
    r.drv.setup();
    r.drv.run(3, "lean");
    const std::vector<float> before = floats(r.drv.read("u"));
    r.drv.finish();
    CHECK(turbolbm_m12b::vtime(r.drv, "u") == 3);
    CHECK(turbolbm_m12b::vtime(r.drv, "rho") == 3);

    std::vector<float> other = s.field;
    std::vector<bool> changed(s.N, false);
    for (std::size_t n = 0; n < s.N; n += 3) {
        other[n] += 5e-5f;
        changed[n] = true;
    }
    r.drv.write_field("force_static", turbolbm_m09b::bytes_of(other));
    CHECK(turbolbm_m12b::vtime(r.drv, "u") != 3);
    CHECK(turbolbm_m12b::vtime(r.drv, "rho") != 3);
    CHECK(r.drv.step() == 3);

    const std::vector<float> after = floats(r.drv.read("u"));
    CHECK(r.drv.finish().moments_passes == 1);
    CHECK(turbolbm_m12b::vtime(r.drv, "u") == 3);
    REQUIRE(after.size() == before.size());
    std::size_t differ_at_changed = 0, differ_elsewhere = 0, n_changed = 0;
    for (std::size_t n = 0; n < s.N; ++n) {
        bool differ = false;
        for (int a = 0; a < s.dim; ++a) differ = differ || turbolbm_m09b::bits_of(after[static_cast<std::size_t>(a) * s.N + n]) != turbolbm_m09b::bits_of(before[static_cast<std::size_t>(a) * s.N + n]);
        if (changed[n]) {
            ++n_changed;
            differ_at_changed += differ ? 1u : 0u;
        } else {
            differ_elsewhere += differ ? 1u : 0u;
        }
    }
    CHECK(n_changed > 0);
    CHECK(differ_at_changed == n_changed);
    CHECK(differ_elsewhere == 0);
}

namespace {

const char* kRepeated = "[CORE-35] setup() repeated while field 'u' still holds the prepared velocity";

std::vector<std::string> core35(const std::vector<std::string>& w) {
    std::vector<std::string> v;
    for (const std::string& t : w)
        if (t.rfind("[CORE-35]", 0) == 0) v.push_back(t);
    return v;
}

}

TEST_CASE("a second setup() while u still holds the prepared velocity warns; an upload or a pass that writes u in between does not") {
    const Spec with_u = base_spec({1e-3, 0.0, 0.0});
    Spec no_u = with_u;
    no_u.derived = {"rho"};
    SUBCASE("(a) setup(), run(3), setup(): exactly one warning") {
        Rig r(no_u);
        const State s = plain_state(no_u);
        load(r, s);
        r.drv.setup();
        CHECK(core35(r.drv.warnings()).empty());
        r.drv.run(3, "lean");
        r.drv.setup();
        const std::vector<std::string> w = r.drv.warnings();
        REQUIRE(w.size() == 1);
        CHECK(w[0].rfind(kRepeated, 0) == 0);
    }
    SUBCASE("(b) the state uploaded again before the second setup(): no warning") {
        Rig r(no_u);
        const State s = plain_state(no_u);
        load(r, s);
        r.drv.setup();
        r.drv.run(3, "lean");
        load(r, s);
        r.drv.setup();
        CHECK(core35(r.drv.warnings()).empty());
    }
    SUBCASE("(c) one writing step, which writes u, before the second setup(): no warning") {
        Rig r(with_u);
        const State s = plain_state(with_u);
        load(r, s);
        r.drv.setup();
        r.drv.run(3, "lean");
        r.drv.run(1, "writing");
        r.drv.setup();
        CHECK(core35(r.drv.warnings()).empty());
    }
    SUBCASE("(d) CheckPolicy::strict: the second setup() throws Configuration beginning with the requirement code") {
        sm::DriverOptions opts;
        opts.checks = sm::CheckPolicy::strict;
        Rig r(no_u, false, opts);
        const State s = plain_state(no_u);
        load(r, s);
        r.drv.setup();
        r.drv.run(3, "lean");
        try {
            r.drv.setup();
            FAIL("the repeated setup() was accepted under CheckPolicy::strict");
        } catch (const turbolbm::Error& e) {
            CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
            CHECK(std::string(e.what()).rfind("[CORE-35]", 0) == 0);
        }
    }
    SUBCASE("(e) u among the derived outputs: setup(), run(3), setup() gives no warning (the moments-only record wrote u back)") {
        Rig r(with_u);
        const State s = plain_state(with_u);
        load(r, s);
        r.drv.setup();
        r.drv.run(3, "lean");
        r.drv.setup();
        CHECK(core35(r.drv.warnings()).empty());
    }
}

TEST_CASE("gap 5 the preparation leaves the velocity invalid when no pass of the moments sequence writes it") {
    SUBCASE("prototype schedule with a force: after setup() u is not valid at time 0") {
        const Spec spec = base_spec({1e-3, 0.0, 0.0});
        Rig r(spec, true);
        load(r, plain_state(spec));
        r.drv.setup();
        CHECK(turbolbm_m12b::vtime(r.drv, "u") != 0);
    }
    SUBCASE("computed schedule without u among the derived outputs: u is not valid at time 0") {
        Spec spec = base_spec({1e-3, 0.0, 0.0});
        spec.derived = {"rho"};
        Rig r(spec);
        load(r, plain_state(spec));
        r.drv.setup();
        CHECK(turbolbm_m12b::vtime(r.drv, "u") != 0);
    }
}

TEST_CASE("restore() carries the prepared-velocity flag: a restored state taken right after setup() still warns at the next setup(); a state with u written does not") {
    Spec with_u = base_spec({1e-3, 0.0, 0.0});
    Spec no_u = with_u;
    no_u.derived = {"rho"};
    SUBCASE("(i) a state taken right after setup(), restored into a fresh driver, then setup(): the warning") {
        const State s = plain_state(no_u);
        sm::RawState st;
        {
            Rig a(no_u);
            load(a, s);
            a.drv.setup();
            st = a.drv.raw_state();
        }
        Rig b(no_u);
        b.drv.restore(st);
        b.drv.setup();
        const std::vector<std::string> w = b.drv.warnings();
        REQUIRE(w.size() == 1);
        CHECK(w[0].rfind(kRepeated, 0) == 0);
    }
    SUBCASE("(ii) a state in which u was written, restored into a driver whose flag was set: no warning") {
        const State s = plain_state(no_u);
        sm::RawState st;
        {
            Rig a(no_u);
            load(a, s);
            a.drv.setup();
            a.drv.write_field("u", turbolbm_m09b::bytes_of(s.u));
            st = a.drv.raw_state();
        }
        Rig b(no_u);
        load(b, s);
        b.drv.setup();
        b.drv.restore(st);
        b.drv.setup();
        CHECK(core35(b.drv.warnings()).empty());
    }
    SUBCASE("(ii-b) the same with a writing step that wrote u (u among the derived outputs)") {
        const State s = plain_state(with_u);
        sm::RawState st;
        {
            Rig a(with_u);
            load(a, s);
            a.drv.setup();
            a.drv.run(3, "lean");
            a.drv.run(1, "writing");
            st = a.drv.raw_state();
        }
        Rig b(with_u);
        load(b, s);
        b.drv.setup();
        b.drv.restore(st);
        b.drv.setup();
        CHECK(core35(b.drv.warnings()).empty());
    }
}
