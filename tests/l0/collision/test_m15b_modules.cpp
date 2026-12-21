#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "../../common/mrt_reference.hpp"
#include "../modules_core/modules_root.hpp"
#include "m15b_assemble.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"

namespace ref = turbolbm_mrt_ref;
using namespace turbolbm::model;

namespace {

constexpr unsigned kDefaultFlavours = 0b111;

std::vector<std::string> sorted(std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    return v;
}

std::vector<std::string> texts(const std::vector<Access>& v) {
    std::vector<std::string> out;
    for (const Access& a : v) out.push_back(a.text);
    return sorted(out);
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

bool has_line(const std::vector<std::string>& lines, const std::string& want) { return std::find(lines.begin(), lines.end(), want) != lines.end(); }

bool has_text(const std::string& t, const std::string& part) { return t.find(part) != std::string::npos; }

const std::string& frag_text(const ModuleRegistry& reg, const std::string& module, const char* file) {
    const Module* m = reg.find(module);
    REQUIRE_MESSAGE(m != nullptr, "module " << module << " is not in modules/ yet");
    const auto it = m->fragment_text.find(file);
    REQUIRE_MESSAGE(it != m->fragment_text.end(), module << ": no fragment text " << std::string(file));
    return it->second;
}

const char* const kLattices[3] = {"d2q9", "d3q15", "d3q19"};

}

TEST_CASE("A1 MRT modules: manifests of collision.mrt.<lattice> equal the table") {
    ModuleRegistry reg;
    REQUIRE_NOTHROW(reg.load_tree(turbolbm_m08::modules_root()));

    for (const char* lat : kLattices) {
        const std::string name = std::string("collision.mrt.") + lat;
        INFO("module " << name);
        const Module* m = reg.find(name);
        REQUIRE_MESSAGE(m != nullptr, "module " << name << " is not in modules/ yet");
        CHECK(m->name == name);
        CHECK(sorted(m->requires_) == sorted({std::string("lattice.") + lat, "equilibrium:f", "velocity:f"}));
        CHECK(m->conflicts.empty());
        CHECK(sorted(m->provides) == sorted({"collide:f", "mrt:f"}));
        CHECK_FALSE(m->generator.has_value());
        CHECK(m->fields.empty());
        CHECK(m->sets.empty());
        CHECK(m->celltypes.empty());
        CHECK(m->uses.empty());
        CHECK(m->passes.empty());
        CHECK(m->lagrangian.empty());
        CHECK(m->state.empty());

        REQUIRE(m->params.size() == 1);
        const ParamDecl& p = m->params[0];
        CHECK(p.name == "mrt_q");
        CHECK(p.type == ParamType::f32_array);
        CHECK(p.len == ref::q_of(lat) * ref::q_of(lat));
        CHECK(p.def.empty());

        REQUIRE(m->fragments.size() == 2);
        struct Exp {
            const char* id;
            const char* file;
            const char* when;
            std::vector<std::string> reads;
        };
        const Exp exp[2] = {{"mrt_collide", "mrt_collide.clh", "force:f", {"f.pop", "f.feq", "f.u", "F", "P.mrt_q"}},
                            {"mrt_collide_noforce", "mrt_collide_noforce.clh", "!force:f", {"f.pop", "f.feq", "P.mrt_q"}}};
        const std::string dir = std::string(lat) == "d3q19" ? "" : "../d3q19/";
        for (const Exp& e : exp) {
            INFO("fragment " << e.id);
            const auto it = std::find_if(m->fragments.begin(), m->fragments.end(), [&](const FragmentDecl& f) { return f.id == name + "/" + e.id; });
            REQUIRE(it != m->fragments.end());
            CHECK(it->stage == Stage::collide);
            CHECK(it->set == "f");
            REQUIRE(it->file.has_value());
            CHECK(*it->file == dir + e.file);
            CHECK(it->when == std::optional<std::string>(e.when));
            CHECK(it->flavours.to_ulong() == kDefaultFlavours);
            CHECK(it->after.empty());
            CHECK(it->before.empty());
            CHECK(texts(it->reads) == sorted(e.reads));
            CHECK(texts(it->writes) == sorted({"f.pop"}));
            CHECK(m->fragment_text.find(dir + e.file) != m->fragment_text.end());
        }
    }
}

TEST_CASE("A1 shared fragment files: the MRT modules of d2q9 and d3q15 name the files of collision.mrt.d3q19, as do thermal.d2q5 and the projected collisions; the files hold the statements of behaviour 5") {
    ModuleRegistry reg;
    REQUIRE_NOTHROW(reg.load_tree(turbolbm_m08::modules_root()));
    const struct {
        const char* module;
        const char* dir;
        std::vector<std::string> stems;
    } shared[] = {{"collision.mrt.d2q9", "../d3q19/", {"mrt_collide", "mrt_collide_noforce"}},
                  {"collision.mrt.d3q15", "../d3q19/", {"mrt_collide", "mrt_collide_noforce"}},
                  {"thermal.d2q5", "../d3q7/", {"thermal_guard", "thermal_moments", "thermal_inlet", "thermal_buoyancy", "thermal_write", "thermal_rate", "thermal_collide", "thermal_outgoing"}},
                  {"collision.srt_projected", "../srt/", {"srt_rate"}},
                  {"collision.trt_projected", "../trt/", {"trt_rate"}}};
    for (const auto& sh : shared) {
        const Module* m = reg.find(sh.module);
        REQUIRE_MESSAGE(m != nullptr, "module " << sh.module << " is not in modules/");
        for (const std::string& stem : sh.stems) {
            INFO("fragment " << sh.module << "/" << stem);
            const auto it = std::find_if(m->fragments.begin(), m->fragments.end(), [&](const FragmentDecl& f) { return f.id == std::string(sh.module) + "/" + stem; });
            REQUIRE(it != m->fragments.end());
            REQUIRE(it->file.has_value());
            CHECK(*it->file == sh.dir + stem + ".clh");
        }
    }
    for (const char* file : {"mrt_collide.clh", "mrt_collide_noforce.clh"}) CHECK_FALSE(norm_lines(frag_text(reg, "collision.mrt.d3q19", file)).empty());

    const std::string& nf = frag_text(reg, "collision.mrt.d3q19", "mrt_collide_noforce.clh");
    const std::vector<std::string> nf_lines = norm_lines(nf);
    CHECK(has_line(nf_lines, "float delta[Q];"));
    CHECK(has_line(nf_lines, "delta[l] = f.pop[l] - f.feq[l];"));
    CHECK(has_line(nf_lines, "float s = 0.0f;"));
    CHECK(has_text(nf, "s = s + P.mrt_q[k * Q + l] * delta[l];"));
    CHECK(has_line(nf_lines, "f.pop[k] = f.pop[k] - s;"));
    CHECK_FALSE(has_text(nf, "f.u"));
    CHECK_FALSE(has_text(nf, "F["));

    const std::string& fo = frag_text(reg, "collision.mrt.d3q19", "mrt_collide.clh");
    const std::vector<std::string> fo_lines = norm_lines(fo);
    CHECK(has_line(fo_lines, "float delta[Q];"));
    CHECK(has_line(fo_lines, "const float uF = f.u[0] * F[0] + f.u[1] * F[1] + f.u[2] * F[2];"));
    CHECK(has_text(fo, "CX[l] * f.u[0] + CY[l] * f.u[1] + CZ[l] * f.u[2]"));
    CHECK(has_text(fo, "CX[l] * F[0] + CY[l] * F[1] + CZ[l] * F[2]"));
    CHECK(has_line(fo_lines, "force_i[l] = W[l] * (3.0f * (cF - uF) + 9.0f * cu * cF);"));
    CHECK(has_line(fo_lines, "delta[l] = f.pop[l] - f.feq[l] + 0.5f * force_i[l];"));
    CHECK(has_line(fo_lines, "float s = 0.0f;"));
    CHECK(has_text(fo, "s = s + P.mrt_q[k * Q + l] * delta[l];"));
    CHECK(has_line(fo_lines, "f.pop[k] = f.pop[k] - s + force_i[k];"));
}

TEST_CASE("A1 MRT modules: D3Q19 with 361 values assembles in both force variants, p_mrt_q is a read-only buffer bound from the parameter") {
    const std::vector<double> q = ref::collision_matrix("d3q19", ref::rates("d3q19", ref::Preset::trt, 1.7));
    REQUIRE(q.size() == 361);
    for (const bool force : {false, true}) {
        INFO("force " << force);
        std::unique_ptr<turbolbm_m15b::Built> b;
        REQUIRE_NOTHROW(b = turbolbm_m15b::build("d3q19", {"collision.mrt.d3q19"}, force, q));
        REQUIRE(!b->ps.kernels.empty());
        std::size_t with_q = 0;
        for (const KernelInfo& k : b->ps.kernels) {
            const auto it = std::find_if(k.args.begin(), k.args.end(), [](const KernelArg& a) { return a.name == "p_mrt_q"; });
            if (it == k.args.end()) continue;
            ++with_q;
            CHECK((it->type == turbolbm::ArgType::buffer_const));
            CHECK((it->src.kind == ArgSource::Kind::param_array));
            CHECK(it->src.name == "mrt_q");
        }
        CHECK(with_q >= 2);
        CHECK(b->ps.text.find("P.mrt_q") != std::string::npos);
    }
}

TEST_CASE("A1 MRT modules: D2Q9 with 81 and D3Q15 with 225 values assemble") {
    CHECK_FALSE(turbolbm_m15b::attempt("d2q9", {"collision.mrt.d2q9"}, true, ref::collision_matrix("d2q9", ref::rates("d2q9", ref::Preset::trt, 1.7))).threw);
    CHECK_FALSE(turbolbm_m15b::attempt("d3q15", {"collision.mrt.d3q15"}, false, ref::collision_matrix("d3q15", ref::rates("d3q15", ref::Preset::unity, 0.9))).threw);
}

TEST_CASE("A1 MRT modules: a wrong number of values, a missing array and a module of another lattice are configuration errors") {
    for (const char* lat : kLattices) {
        const std::size_t q = ref::q_of(lat);
        const std::string module = std::string("collision.mrt.") + lat;
        INFO("lattice " << lat);
        for (const std::size_t n : {std::size_t{81}, q * q - 1, q * q + 1}) {
            if (n == q * q) continue;
            const turbolbm_m15b::Outcome o = turbolbm_m15b::attempt(lat, {module}, true, std::vector<double>(n, 0.0));
            INFO(n << " values");
            REQUIRE_MESSAGE(o.threw, "the wrong length was accepted");
            CHECK(o.assembly_error);
            CHECK((o.code == ErrorCode::E_MISSING_VALUE));
        }
        const turbolbm_m15b::Outcome none = turbolbm_m15b::attempt(lat, {module}, true, std::nullopt);
        REQUIRE_MESSAGE(none.threw, "the missing array was accepted");
        CHECK((none.code == ErrorCode::E_MISSING_VALUE));
    }
    {
        const turbolbm_m15b::Outcome o = turbolbm_m15b::attempt("d3q19", {"collision.mrt.d2q9"}, true, std::vector<double>(81, 0.0));
        REQUIRE_MESSAGE(o.threw, "collision.mrt.d2q9 assembled on lattice.d3q19");
        CHECK(o.assembly_error);
        CHECK((o.code == ErrorCode::E_REQUIRES));
        const turbolbm_m15b::Outcome o2 = turbolbm_m15b::attempt("d3q15", {"collision.mrt.d3q19"}, true, std::vector<double>(361, 0.0));
        REQUIRE_MESSAGE(o2.threw, "collision.mrt.d3q19 assembled on lattice.d3q15");
        CHECK((o2.code == ErrorCode::E_REQUIRES));
    }
}

TEST_CASE("A1 MRT modules: two collision operators, and the subgrid model with MRT (mrt:f), are conflicts") {
    const std::vector<double> q = ref::collision_matrix("d3q19", ref::rates("d3q19", ref::Preset::trt, 1.7));
    for (const bool force : {true, false}) {
        INFO("force " << force);
        const turbolbm_m15b::Outcome sub = turbolbm_m15b::attempt("d3q19", {"collision.mrt.d3q19", "subgrid.smagorinsky"}, force, q);
        REQUIRE_MESSAGE(sub.threw, "MRT with the subgrid model assembled");
        CHECK(sub.assembly_error);
        CHECK((sub.code == ErrorCode::E_CONFLICT));
        for (const char* other : {"collision.srt", "collision.trt"}) {
            const turbolbm_m15b::Outcome two = turbolbm_m15b::attempt("d3q19", {"collision.mrt.d3q19", other}, force, q);
            REQUIRE_MESSAGE(two.threw, "MRT with " << other << " assembled");
            CHECK(two.assembly_error);
        }
        const turbolbm_m15b::Outcome mm = turbolbm_m15b::attempt("d3q19", {"collision.mrt.d3q19", "collision.mrt.d3q15"}, force, q);
        CHECK(mm.threw);
    }
}
