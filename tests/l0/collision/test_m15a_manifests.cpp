#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"

using namespace turbolbm::model;

namespace {

constexpr unsigned kDefaultFlavours = 0b111;
constexpr unsigned kAllFlavours = 0b111;
constexpr unsigned kWritingOnly = 0b110;

std::vector<std::string> sorted(std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    return v;
}

std::vector<std::string> texts(const std::vector<Access>& v) {
    std::vector<std::string> out;
    for (const Access& a : v) out.push_back(a.text);
    return sorted(out);
}

struct ExpFrag {
    std::string id, stage_name;
    Stage stage;
    std::string set, file;
    std::optional<std::string> when;
    unsigned flavours;
    std::vector<std::string> after, reads, writes;
};

struct ExpModule {
    std::string name;
    std::vector<std::string> requires_, conflicts, provides;
    std::vector<ExpFrag> fragments;
};

std::vector<ExpModule> expected_modules() {
    std::vector<ExpModule> m;
    m.push_back({"collision.trt",
                 {"equilibrium:f", "velocity:f"},
                 {},
                 {"collide:f"},
                 {{"collision.trt/trt_rate", "relaxation", Stage::relaxation, "f", "trt_rate.clh", std::nullopt, kDefaultFlavours, {}, {"P.omega"}, {"f.omega"}},
                  {"collision.trt/trt_collide", "collide", Stage::collide, "f", "trt_collide.clh", "force:f", kDefaultFlavours, {},
                   {"f.pop", "f.feq", "f.u", "F", "f.omega", "P.trt_lambda"}, {"f.pop"}},
                  {"collision.trt/trt_collide_noforce", "collide", Stage::collide, "f", "trt_collide_noforce.clh", "!force:f", kDefaultFlavours, {},
                   {"f.pop", "f.feq", "f.omega", "P.trt_lambda"}, {"f.pop"}}}});
    m.push_back({"subgrid.smagorinsky",
                 {"collide:f"},
                 {"mrt:f"},
                 {"subgrid:f", "subgrid_local:f"},
                 {{"subgrid.smagorinsky/smagorinsky", "relaxation", Stage::relaxation, "f", "smagorinsky.clh", "force:f", kAllFlavours,
                   {"collision.srt", "collision.trt", "collision.rr", "collision.hrr", "collision.srt_projected", "collision.trt_projected", "collision.cumulant", "collision.cumulant_d3q19"}, {"f.pop", "f.feq", "f.u", "F", "f.rho", "P.omega", "P.les_cs"}, {"f.omega"}},
                  {"subgrid.smagorinsky/smagorinsky_noforce", "relaxation", Stage::relaxation, "f", "smagorinsky_noforce.clh", "!force:f", kAllFlavours,
                   {"collision.srt", "collision.trt", "collision.rr", "collision.hrr", "collision.srt_projected", "collision.trt_projected", "collision.cumulant", "collision.cumulant_d3q19"}, {"f.pop", "f.feq", "f.rho", "P.omega", "P.les_cs"}, {"f.omega"}}}});
    m.push_back({"subgrid.nu_t",
                 {"subgrid:f"},
                 {},
                 {},
                 {{"subgrid.nu_t/nu_t", "relaxation", Stage::relaxation, "f", "nu_t.clh", std::nullopt, kWritingOnly,
                   {"subgrid.smagorinsky", "subgrid.wale", "collision.rr", "collision.hrr", "collision.cumulant", "collision.cumulant_d3q19"}, {"P.omega", "f.omega"}, {"nu_t"}}}});
    return m;
}

std::vector<std::string> norm_lines(const std::string& t) {
    std::vector<std::string> out;
    std::size_t b = 0;
    while (b <= t.size()) {
        std::size_t e = t.find('\n', b);
        if (e == std::string::npos) e = t.size();
        const std::string l = t.substr(b, e - b);
        const auto first = l.find_first_not_of(" \t\r");
        if (first != std::string::npos) {
            const auto last = l.find_last_not_of(" \t\r");
            out.push_back(l.substr(first, last - first + 1));
        }
        b = e + 1;
    }
    return out;
}

const std::string& frag_text(const ModuleRegistry& reg, const char* module, const char* file) {
    const Module* m = reg.find(module);
    REQUIRE_MESSAGE(m != nullptr, "module " << std::string(module) << " is not in modules/ yet");
    const auto it = m->fragment_text.find(file);
    REQUIRE_MESSAGE(it != m->fragment_text.end(), std::string(module) << ": no fragment text " << std::string(file));
    return it->second;
}

}

TEST_CASE("A1 manifests: collision.trt, subgrid.smagorinsky and subgrid.nu_t equal the tables") {
    ModuleRegistry reg;
    REQUIRE_NOTHROW(reg.load_tree(turbolbm_m08::modules_root()));

    for (const ExpModule& e : expected_modules()) {
        INFO("module " << e.name);
        const Module* m = reg.find(e.name);
        REQUIRE_MESSAGE(m != nullptr, "module " << e.name << " is not in modules/ yet");
        CHECK(m->name == e.name);
        CHECK(sorted(m->requires_) == sorted(e.requires_));
        CHECK(sorted(m->conflicts) == sorted(e.conflicts));
        CHECK(sorted(m->provides) == sorted(e.provides));
        CHECK_FALSE(m->generator.has_value());
        CHECK(m->sets.empty());
        CHECK(m->celltypes.empty());
        CHECK(m->uses.empty());
        CHECK(m->passes.empty());
        CHECK(m->lagrangian.empty());
        CHECK(m->state.empty());

        REQUIRE(m->fragments.size() == e.fragments.size());
        for (const ExpFrag& ef : e.fragments) {
            INFO("fragment " << ef.id);
            const auto it = std::find_if(m->fragments.begin(), m->fragments.end(), [&](const FragmentDecl& f) { return f.id == ef.id; });
            REQUIRE(it != m->fragments.end());
            CHECK(it->stage == ef.stage);
            CHECK(it->set == ef.set);
            REQUIRE(it->file.has_value());
            CHECK(*it->file == ef.file);
            CHECK(it->when == ef.when);
            CHECK(it->flavours.to_ulong() == ef.flavours);
            CHECK(sorted(it->after) == sorted(ef.after));
            CHECK(it->before.empty());
            CHECK(texts(it->reads) == sorted(ef.reads));
            CHECK(texts(it->writes) == sorted(ef.writes));
            const auto t = m->fragment_text.find(ef.file);
            REQUIRE(t != m->fragment_text.end());
            CHECK_FALSE(norm_lines(t->second).empty());
        }
    }

    SUBCASE("collision.trt: parameters omega (open [0, 2], no default) and trt_lambda (open [0, 100], default 3/16)") {
        const Module* m = reg.find("collision.trt");
        REQUIRE(m != nullptr);
        REQUIRE(m->params.size() == 2);
        const auto find = [&](const char* n) -> const ParamDecl* {
            for (const ParamDecl& p : m->params)
                if (p.name == n) return &p;
            return nullptr;
        };
        const ParamDecl* om = find("omega");
        REQUIRE(om != nullptr);
        CHECK(om->type == ParamType::f32);
        CHECK(om->len == 1);
        CHECK(om->def.empty());
        REQUIRE(om->range.has_value());
        CHECK((*om->range)[0] == 0.0);
        CHECK((*om->range)[1] == 2.0);
        CHECK(om->range_open);
        const ParamDecl* la = find("trt_lambda");
        REQUIRE(la != nullptr);
        CHECK(la->type == ParamType::f32);
        CHECK(la->len == 1);
        CHECK(la->def == std::vector<double>{0.1875});
        REQUIRE(la->range.has_value());
        CHECK((*la->range)[0] == 0.0);
        CHECK((*la->range)[1] == 100.0);
        CHECK(la->range_open);
        CHECK(m->fields.empty());
    }
    SUBCASE("subgrid.smagorinsky: parameter les_cs, default 0.1, closed range [0, 1]") {
        const Module* m = reg.find("subgrid.smagorinsky");
        REQUIRE(m != nullptr);
        REQUIRE(m->params.size() == 1);
        const ParamDecl& p = m->params[0];
        CHECK(p.name == "les_cs");
        CHECK(p.type == ParamType::f32);
        CHECK(p.len == 1);
        CHECK(p.def == std::vector<double>{0.1});
        REQUIRE(p.range.has_value());
        CHECK((*p.range)[0] == 0.0);
        CHECK((*p.range)[1] == 1.0);
        CHECK_FALSE(p.range_open);
        CHECK(m->fields.empty());
    }
    SUBCASE("subgrid.nu_t: field nu_t, f32 scalar, mirrored, derived, si_exponents [2, -1, 0, 0], output on; no parameter") {
        const Module* m = reg.find("subgrid.nu_t");
        REQUIRE(m != nullptr);
        CHECK(m->params.empty());
        REQUIRE(m->fields.size() == 1);
        const FieldDecl& f = m->fields[0];
        CHECK(f.name == "nu_t");
        CHECK(f.element == Elem::f32);
        CHECK(f.kind == FieldKind::scalar);
        CHECK(f.components == 1);
        CHECK(f.mirror == Mirror::mirrored);
        CHECK(f.persistence == Persistence::derived);
        CHECK(f.si_exponents == std::array<int32_t, 4>{2, -1, 0, 0});
        CHECK(f.output);
    }
}

TEST_CASE("A3 collision fragment texts are exact") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const auto check = [&](const char* module, const char* file, const std::vector<std::string>& want) {
        INFO(module << "/" << file);
        CHECK(norm_lines(frag_text(reg, module, file)) == want);
    };

    check("collision.trt", "trt_rate.clh", {"f.omega = P.omega;"});
    check("collision.trt", "trt_collide.clh",
          {"const float omega_m = 1.0f / (P.trt_lambda / (1.0f / f.omega - 0.5f) + 0.5f);",
           "const float keep_p = 1.0f - 0.5f * f.omega;",
           "const float keep_m = 1.0f - 0.5f * omega_m;",
           "const float uF = f.u[0] * F[0] + f.u[1] * F[1] + f.u[2] * F[2];",
           "f.pop[0] = f.pop[0] - f.omega * (f.pop[0] - f.feq[0]) + keep_p * (W[0] * (-3.0f * uF));",
           "for (int i = 1; i < Q; i += 2) {",
           "const float cu = CX[i] * f.u[0] + CY[i] * f.u[1] + CZ[i] * f.u[2];",
           "const float cF = CX[i] * F[0] + CY[i] * F[1] + CZ[i] * F[2];",
           "const float sp = keep_p * (W[i] * (9.0f * cu * cF - 3.0f * uF));",
           "const float sm = keep_m * (W[i] * (3.0f * cF));",
           "const float a = f.omega * (0.5f * (f.pop[i] + f.pop[i + 1]) - 0.5f * (f.feq[i] + f.feq[i + 1]));",
           "const float b = omega_m * (0.5f * (f.pop[i] - f.pop[i + 1]) - 0.5f * (f.feq[i] - f.feq[i + 1]));",
           "f.pop[i] = f.pop[i] - a - b + sp + sm;",
           "f.pop[i + 1] = f.pop[i + 1] - a + b + sp - sm;",
           "}"});
    check("collision.trt", "trt_collide_noforce.clh",
          {"const float omega_m = 1.0f / (P.trt_lambda / (1.0f / f.omega - 0.5f) + 0.5f);",
           "f.pop[0] = f.pop[0] - f.omega * (f.pop[0] - f.feq[0]);",
           "for (int i = 1; i < Q; i += 2) {",
           "const float a = f.omega * (0.5f * (f.pop[i] + f.pop[i + 1]) - 0.5f * (f.feq[i] + f.feq[i + 1]));",
           "const float b = omega_m * (0.5f * (f.pop[i] - f.pop[i + 1]) - 0.5f * (f.feq[i] - f.feq[i + 1]));",
           "f.pop[i] = f.pop[i] - a - b;",
           "f.pop[i + 1] = f.pop[i + 1] - a + b;",
           "}"});

    const std::vector<std::string> head = {
        "float pxx = 0.0f, pyy = 0.0f, pzz = 0.0f, pxy = 0.0f, pyz = 0.0f, pxz = 0.0f;",
        "for (int k = 0; k < Q; k++) {",
        "const float d = f.pop[k] - f.feq[k];",
        "pxx = pxx + CX[k] * CX[k] * d;",
        "pyy = pyy + CY[k] * CY[k] * d;",
        "pzz = pzz + CZ[k] * CZ[k] * d;",
        "pxy = pxy + CX[k] * CY[k] * d;",
        "pyz = pyz + CY[k] * CZ[k] * d;",
        "pxz = pxz + CX[k] * CZ[k] * d;",
        "}"};
    const std::vector<std::string> force = {
        "pxx = pxx + F[0] * f.u[0];",
        "pyy = pyy + F[1] * f.u[1];",
        "pzz = pzz + F[2] * f.u[2];",
        "pxy = pxy + 0.5f * (F[0] * f.u[1] + f.u[0] * F[1]);",
        "pyz = pyz + 0.5f * (F[1] * f.u[2] + f.u[1] * F[2]);",
        "pxz = pxz + 0.5f * (F[0] * f.u[2] + f.u[0] * F[2]);"};
    const std::vector<std::string> tail = {
        "const float n2 = pxx * pxx + pyy * pyy + pzz * pzz + 2.0f * (pxy * pxy + pyz * pyz + pxz * pxz);",
        "const float tau0 = 1.0f / P.omega;",
        "const float tau = 0.5f * (tau0 + sqrt(tau0 * tau0 + 25.4558449f * (P.les_cs * P.les_cs) * sqrt(n2) / f.rho));",
        "f.omega = P.omega * (tau0 / tau);"};
    std::vector<std::string> with_force = head, without_force = head;
    with_force.insert(with_force.end(), force.begin(), force.end());
    with_force.insert(with_force.end(), tail.begin(), tail.end());
    without_force.insert(without_force.end(), tail.begin(), tail.end());
    check("subgrid.smagorinsky", "smagorinsky.clh", with_force);
    check("subgrid.smagorinsky", "smagorinsky_noforce.clh", without_force);
    check("subgrid.nu_t", "nu_t.clh", {"FIELD_WRITE(nu_t, n, (P.omega - f.omega) / (3.0f * P.omega * f.omega));"});
}
