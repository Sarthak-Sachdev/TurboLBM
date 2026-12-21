#include <ostream>

#include <doctest/doctest.h>

#include <optional>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim_core/m111a_rig.hpp"
#include "sim_core/m12c_rig.hpp"

using namespace turbolbm_m111a;

namespace {

const std::string kA045 = "[CORE-29] u_max = 0.45 > 0.4 with tau = 0.8 >= 0.55: above the practical stability limit" + suggest();
const std::string kB = "[CORE-29] tau = 0.5005 < 0.55 and below 1/2 + u_max/8 = 0.525 (u_max = 0.2)" + suggest();
const std::string kC = "[CORE-29] grid Reynolds number u_max/nu = 1200.03 > 10 (u_max = 0.2, nu = 0.000166662)" + suggest();
const std::string kD = "[CORE-29] tau = 2.5 > 2: accuracy degrades for large tau";
const std::string kLes = "[CORE-29] parameter 'les_cs' of module 'subgrid.smagorinsky' = 0.35 lies outside the recommended range [0, 0.3]";
const double kOmegaB = static_cast<double>(static_cast<float>(1.0 / 0.5005));

std::string force_text(int from, const char* magnitude) {
    return "[CORE-11] force parameters: 0 < |f| < 1e-5 from step " + std::to_string(from) + " on (|f| = " + magnitude + ", set by 'body_force')";
}

void check_record(const sm::Warning& w, const char* requirement, const char* subject, const std::string& text, std::uint64_t step) {
    CHECK(w.requirement == requirement);
    CHECK(w.subject == subject);
    CHECK(w.text == text);
    CHECK(w.step == step);
}

md::ModelConfig force_config(double fx) {
    md::ModelConfig cfg = flow_config(1.6, true);
    cfg.params["body_force"] = md::ParamValue{{fx, 0.0, 0.0}, false};
    return cfg;
}

}

TEST_CASE("warnings at setup and at set_parameter") {
    SUBCASE("setup: u 0.45 at one cell with omega 1.25 gives (a) alone, as a record of step 0") {
        Rig r(flow_config(1.25, true), {}, peak_state(0.45f));
        r.drv->setup();
        CHECK(r.drv->warnings() == std::vector<std::string>{kA045});
        const std::vector<sm::Warning> rec = r.drv->warning_records();
        REQUIRE(rec.size() == 1);
        check_record(rec[0], "CORE-29", "(a)", kA045, 0);
    }
    SUBCASE("setup: u 0.2 with tau 0.5005 gives (b) then (c)") {
        Rig r(flow_config(kOmegaB, true), {}, peak_state(0.2f));
        r.drv->setup();
        CHECK(r.drv->warnings() == std::vector<std::string>{kB, kC});
        const std::vector<sm::Warning> rec = r.drv->warning_records();
        REQUIRE(rec.size() == 2);
        check_record(rec[0], "CORE-29", "(b)", kB, 0);
        check_record(rec[1], "CORE-29", "(c)", kC, 0);
        CHECK(texts_of(rec) == r.drv->warnings());
    }
    SUBCASE("setup: les_cs 0.35 warns after the warning texts; 0.3 and 0 are silent") {
        Rig r(flow_config(kOmegaB, true, 0.35), {}, peak_state(0.2f));
        r.drv->setup();
        CHECK(r.drv->warnings() == std::vector<std::string>{kB, kC, kLes});
        const std::vector<sm::Warning> rec = r.drv->warning_records();
        REQUIRE(rec.size() == 3);
        check_record(rec[2], "CORE-29", "subgrid.smagorinsky.les_cs", kLes, 0);
        for (const double cs : {0.3, 0.0}) {
            INFO("les_cs " << cs);
            Rig q(flow_config(1.6, true, cs), {}, peak_state(0.0f));
            q.drv->setup();
            CHECK(q.drv->warnings().empty());
            CHECK(q.drv->warning_records().empty());
        }
    }
    SUBCASE("setup: a flow at rest and a gentle one raise no stability text (a flow started from rest gets no (a) to (c))") {
        Rig r(flow_config(1.6, true), {}, smooth_state());
        r.drv->setup();
        CHECK(r.drv->warnings().empty());
    }
    SUBCASE("strict: setup() throws Configuration with the first text, the step stays 0") {
        Rig r(flow_config(1.25, true), strict_options(), peak_state(0.45f));
        const Thrown t = catch_error([&] { r.drv->setup(); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::Configuration);
        CHECK(t.what == kA045);
        CHECK(r.drv->step() == 0u);
    }
    SUBCASE("after a clean setup(): omega 0.4 adds (d) at the driver time; a second value adds nothing (deduplicated); setup() clears and re-evaluates") {
        Rig r(flow_config(1.6, true), {}, smooth_state());
        r.drv->setup();
        REQUIRE(r.drv->warnings().empty());
        r.drv->run(5, "lean");
        REQUIRE(r.drv->step() == 5u);
        r.drv->set_parameter("omega", std::vector<double>{0.4});
        std::vector<sm::Warning> rec = r.drv->warning_records();
        REQUIRE(rec.size() == 1);
        check_record(rec[0], "CORE-29", "(d)", kD, r.drv->step());
        CHECK(r.drv->warnings() == std::vector<std::string>{kD});
        r.drv->set_parameter("omega", std::vector<double>{0.3});
        rec = r.drv->warning_records();
        REQUIRE(rec.size() == 1);
        check_record(rec[0], "CORE-29", "(d)", kD, 5);
        r.drv->setup();
        rec = r.drv->warning_records();
        REQUIRE(rec.size() == 1);
        check_record(rec[0], "CORE-29", "(d)", "[CORE-29] tau = 3.33333 > 2: accuracy degrades for large tau", 0);
    }
    SUBCASE("before the first setup() u_max is 0: a value that needs u_max raises nothing; a table or a constant of rule (d) records at step 0") {
        Rig r(flow_config(1.6, true), {}, smooth_state());
        r.drv->set_parameter("omega", std::vector<double>{kOmegaB});
        CHECK(r.drv->warning_records().empty());
        r.drv->set_parameter("omega", std::vector<double>{0.4});
        const std::vector<sm::Warning> rec = r.drv->warning_records();
        REQUIRE(rec.size() == 1);
        check_record(rec[0], "CORE-29", "(d)", kD, 0);
    }
    SUBCASE("strict: set_parameter throws Configuration with the text, adds no record, leaves the value unchanged and the driver usable") {
        const auto final_fields = [](bool refuse) {
            Rig r(flow_config(1.6, true), refuse ? strict_options() : sm::DriverOptions{}, smooth_state());
            r.drv->setup();
            r.drv->run(5, "lean");
            if (refuse) {
                const Thrown t = catch_error([&] { r.drv->set_parameter("omega", std::vector<double>{0.4}); });
                CHECK(t.thrown);
                CHECK(t.kind == turbolbm::ErrorKind::Configuration);
                CHECK(t.what == kD);
                CHECK(r.drv->warning_records().empty());
                CHECK(r.drv->warnings().empty());
                CHECK_NOTHROW(r.drv->set_parameter("omega", std::vector<double>{1.7}));
                CHECK_NOTHROW(r.drv->set_parameter("omega", std::vector<double>{1.6}));
            }
            CHECK_NOTHROW(r.drv->run(1, "lean"));
            CHECK(r.drv->step() == 6u);
            return r.drv->raw_state().fields;
        };
        const auto refused = final_fields(true), twin = final_fields(false);
        CHECK((refused == twin));
    }
    SUBCASE("set_parameter les_cs: 0.3 silent, 0.35 records at the driver time, a later 0.5 is deduplicated; a table point carries its time") {
        Rig r(flow_config(1.6, true), {}, smooth_state());
        r.drv->setup();
        r.drv->run(2, "lean");
        r.drv->set_parameter("les_cs", std::vector<double>{0.3});
        CHECK(r.drv->warning_records().empty());
        r.drv->set_parameter("les_cs", std::vector<double>{0.35});
        std::vector<sm::Warning> rec = r.drv->warning_records();
        REQUIRE(rec.size() == 1);
        check_record(rec[0], "CORE-29", "subgrid.smagorinsky.les_cs", kLes, 2);
        r.drv->set_parameter("les_cs", std::vector<double>{0.5});
        rec = r.drv->warning_records();
        REQUIRE(rec.size() == 1);
        check_record(rec[0], "CORE-29", "subgrid.smagorinsky.les_cs", kLes, 2);

        Rig q(flow_config(1.6, true), {}, smooth_state());
        q.drv->setup();
        q.drv->set_parameter("les_cs", turbolbm_m12c::make_table({0.0, 2.5}, {{0.1}, {0.35}}));
        const std::vector<sm::Warning> tq = q.drv->warning_records();
        REQUIRE(tq.size() == 1);
        check_record(tq[0], "CORE-29", "subgrid.smagorinsky.les_cs",
                     "[CORE-29] parameter 'les_cs' of module 'subgrid.smagorinsky' = 0.35 at time 2.5 lies outside the recommended range [0, 0.3]", 0);
    }
    SUBCASE("strict: les_cs 0.35 at set_parameter throws with the C_S text") {
        Rig r(flow_config(1.6, true), strict_options(), smooth_state());
        r.drv->setup();
        const Thrown t = catch_error([&] { r.drv->set_parameter("les_cs", std::vector<double>{0.35}); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::Configuration);
        CHECK(t.what == kLes);
        CHECK(r.drv->warning_records().empty());
    }
}

TEST_CASE("values set after setup(): constants, table points, deduplication, strict") {
    SUBCASE("a constant: silent values add nothing; 5e-6 set at T = 3 adds the run-time text; 6e-6 later is deduplicated") {
        Rig r(force_config(1e-3), {}, smooth_state());
        r.drv->setup();
        REQUIRE(r.drv->warnings().empty());
        r.drv->run(3, "lean");
        for (const double fx : {0.0, 1e-3, 1.01e-5}) {
            INFO("body_force x " << fx);
            r.drv->set_parameter("body_force", std::vector<double>{fx, 0.0, 0.0});
            CHECK(r.drv->warning_records().empty());
        }
        r.drv->set_parameter("body_force", std::vector<double>{5e-6, 0.0, 0.0});
        std::vector<sm::Warning> rec = r.drv->warning_records();
        REQUIRE(rec.size() == 1);
        check_record(rec[0], "CORE-11", "body_force", force_text(3, "5e-06"), 3);
        CHECK(r.drv->warnings() == std::vector<std::string>{force_text(3, "5e-06")});
        r.drv->run(1, "lean");
        r.drv->set_parameter("body_force", std::vector<double>{6e-6, 0.0, 0.0});
        rec = r.drv->warning_records();
        REQUIRE(rec.size() == 1);
        check_record(rec[0], "CORE-11", "body_force", force_text(3, "5e-06"), 3);
        r.drv->set_parameter("body_force", std::vector<double>{0.0, 0.0, 0.0});
        CHECK(r.drv->warning_records().size() == 1);
    }
    SUBCASE("a table with the point (2e-6, 0, 0) at time 7 warns from step 7; a point at the fractional time 6.2 warns from step 7 (ceil); a point at time 0 from step 0") {
        {
            Rig r(force_config(1e-3), {}, smooth_state());
            r.drv->setup();
            r.drv->set_parameter("body_force", sm::ParamTable{{0.0, 7.0}, {{1e-3, 0.0, 0.0}, {2e-6, 0.0, 0.0}}});
            const std::vector<sm::Warning> rec = r.drv->warning_records();
            REQUIRE(rec.size() == 1);
            check_record(rec[0], "CORE-11", "body_force", force_text(7, "2e-06"), 0);
        }
        {
            Rig r(force_config(1e-3), {}, smooth_state());
            r.drv->setup();
            r.drv->set_parameter("body_force", sm::ParamTable{{0.0, 6.2}, {{1e-3, 0.0, 0.0}, {2e-6, 0.0, 0.0}}});
            const std::vector<sm::Warning> rec = r.drv->warning_records();
            REQUIRE(rec.size() == 1);
            check_record(rec[0], "CORE-11", "body_force", force_text(7, "2e-06"), 0);
        }
        {
            Rig r(force_config(1e-3), {}, smooth_state());
            r.drv->setup();
            r.drv->set_parameter("body_force", sm::ParamTable{{0.0, 5.0}, {{3e-6, 0.0, 0.0}, {1e-3, 0.0, 0.0}}});
            const std::vector<sm::Warning> rec = r.drv->warning_records();
            REQUIRE(rec.size() == 1);
            check_record(rec[0], "CORE-11", "body_force", force_text(0, "3e-06"), 0);
        }
        {
            Rig r(force_config(1e-3), {}, smooth_state());
            r.drv->setup();
            r.drv->set_parameter("body_force", sm::ParamTable{{0.0, 7.0}, {{1e-3, 0.0, 0.0}, {2e-3, 0.0, 0.0}}});
            CHECK(r.drv->warning_records().empty());
        }
    }
    SUBCASE("a value below the bound at setup() is a host-step record (subject = its text); a run-time value adds its own record") {
        Rig r(force_config(5e-6), {}, smooth_state());
        r.drv->setup();
        std::vector<sm::Warning> rec = r.drv->warning_records();
        REQUIRE(rec.size() == 1);
        CHECK(rec[0].requirement == "CORE-11");
        CHECK(rec[0].subject == rec[0].text);
        CHECK(rec[0].text == "[CORE-11] force density: 0 < |f| < 1e-5 in 256 cell(s), first at (0, 0, 0)");
        CHECK(rec[0].step == 0u);
        r.drv->run(2, "lean");
        r.drv->set_parameter("body_force", std::vector<double>{4e-6, 0.0, 0.0});
        rec = r.drv->warning_records();
        REQUIRE(rec.size() == 2);
        check_record(rec[1], "CORE-11", "body_force", force_text(2, "4e-06"), 2);
    }
    SUBCASE("strict: the constant and the table are refused with the text, the old value is kept (the next read of u equals a run without the call)") {
        const auto u_after = [](bool refuse) {
            Rig r(force_config(1e-3), refuse ? strict_options() : sm::DriverOptions{}, smooth_state());
            r.drv->setup();
            r.drv->run(3, "lean");
            if (refuse) {
                const Thrown a = catch_error([&] { r.drv->set_parameter("body_force", std::vector<double>{5e-6, 0.0, 0.0}); });
                CHECK(a.thrown);
                CHECK(a.kind == turbolbm::ErrorKind::Configuration);
                CHECK(a.what == force_text(3, "5e-06"));
                const Thrown b = catch_error([&] { r.drv->set_parameter("body_force", sm::ParamTable{{0.0, 7.0}, {{1e-3, 0.0, 0.0}, {2e-6, 0.0, 0.0}}}); });
                CHECK(b.thrown);
                CHECK(b.kind == turbolbm::ErrorKind::Configuration);
                CHECK(b.what == force_text(7, "2e-06"));
                CHECK(r.drv->warning_records().empty());
                CHECK_NOTHROW(r.drv->set_parameter("body_force", std::vector<double>{1e-3, 0.0, 0.0}));
            }
            r.drv->run(2, "lean");
            return r.drv->read("u");
        };
        const std::vector<std::byte> refused = u_after(true), twin = u_after(false);
        REQUIRE(refused.size() == twin.size());
        CHECK((refused == twin));
    }
}

TEST_CASE("two shear-rate parameters are refused at construction") {
    turbolbm_m17a::TempTree tmp("m111a_shear");
    const char* toml =
        "[module]\nname = \"test.shear\"\nrequires = [\"collision.srt\"]\n\n"
        "[[param]]\nname = \"shear_p\"\ntype = \"f32\"\ndefault = 0.25\nrange = [0.0, 8.0]\nshear_rate = true\n\n"
        "[[field]]\nname = \"shear_out\"\nelement = \"f32\"\nkind = \"scalar\"\nmirror = \"mirrored\"\npersistence = \"derived\"\nsi_exponents = [0, 0, 0, 0]\noutput = true\n\n"
        "[[fragment]]\nstage = \"relaxation\"\nset = \"f\"\nfile = \"shear.clh\"\nflavours = [\"writing\", \"moments-only\"]\nafter = [\"collision.srt\"]\nreads = [\"P.shear_p\"]\nwrites = [\"shear_out\"]\n";
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(turbolbm_m17a::write_and_parse(tmp, "shear", toml, {{"shear.clh", "FIELD_WRITE(shear_out, n, P.shear_p);\n"}}));
    md::ModelConfig cfg = flow_config(1.6);
    cfg.modules.insert(cfg.modules.end() - 1, "test.shear");
    const Thrown t = catch_error([&] { Rig r(cfg, {}, smooth_state(), {}, reg); });
    CHECK(t.thrown);
    CHECK(t.kind == turbolbm::ErrorKind::Configuration);
    CHECK(t.what == "ARCH-29: more than one shear-rate parameter: 'collision.srt.omega', 'test.shear.shear_p'");
    CHECK_NOTHROW(Rig(flow_config(1.6), {}, smooth_state()));
}

TEST_CASE("two force parameters: the sum of both is checked when one of them is set") {
    turbolbm_m17a::TempTree tmp("m111a_force2");
    const char* toml =
        "[module]\nname = \"test.force2\"\nrequires = [\"collision.srt\"]\n\n"
        "[[param]]\nname = \"extra_force\"\ntype = \"vec3\"\ndefault = [0.0, 0.0, 0.0]\nforce = true\n\n"
        "[[fragment]]\nstage = \"force\"\nfile = \"force2.clh\"\nafter = [\"force.uniform\"]\nreads = [\"P.extra_force\"]\nwrites = [\"F\"]\n";
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(turbolbm_m17a::write_and_parse(tmp, "force2", toml, {{"force2.clh", "F[0] += P.extra_force[0];\nF[1] += P.extra_force[1];\nF[2] += P.extra_force[2];\n"}}));
    md::ModelConfig cfg = flow_config(1.6);
    cfg.modules.insert(cfg.modules.end() - 1, "test.force2");
    cfg.params["body_force"] = md::ParamValue{{0.25, 0.0, 0.0}, false};
    cfg.params["extra_force"] = md::ParamValue{{-0.25, 0.0, 0.0}, false};
    Rig r(cfg, {}, smooth_state(), {}, reg);
    r.drv->setup();
    CHECK(r.drv->warning_records().empty());
    r.drv->run(2, "lean");

    r.drv->set_parameter("extra_force", std::vector<double>{-0.2499955, 0.0, 0.0});
    const float s1 = 0.25f + static_cast<float>(-0.2499955);
    const std::optional<sm::Warning> w1 = sm::core11_parameter_warning({s1, 0.0f, 0.0f}, "extra_force", 2);
    REQUIRE(w1.has_value());
    std::vector<sm::Warning> rec = r.drv->warning_records();
    REQUIRE(rec.size() == 1);
    CHECK(rec[0].requirement == "CORE-11");
    CHECK(rec[0].subject == "extra_force");
    CHECK(rec[0].text == w1->text);
    CHECK(rec[0].step == 2u);

    r.drv->run(1, "lean");
    r.drv->set_parameter("body_force", std::vector<double>{0.2499925, 0.0, 0.0});
    const float s2 = static_cast<float>(0.2499925) + static_cast<float>(-0.2499955);
    const std::optional<sm::Warning> w2 = sm::core11_parameter_warning({s2, 0.0f, 0.0f}, "body_force", 3);
    REQUIRE(w2.has_value());
    rec = r.drv->warning_records();
    REQUIRE(rec.size() == 2);
    CHECK(rec[1].subject == "body_force");
    CHECK(rec[1].text == w2->text);
    CHECK(rec[1].step == 3u);
}
