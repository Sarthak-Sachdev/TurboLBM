#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "base/error.hpp"
#include "model/assembler/assembler.hpp"
#include "model/lattice/lattice.hpp"
#include "model/lattice/module_text.hpp"
#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"

namespace md = turbolbm::model;

namespace {

const std::vector<std::string_view> kFiles = {"module.toml", "moments.clh", "velocity.clh", "velocity_noforce.clh", "equilibrium.clh"};

std::string read_bytes(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot read " << p.string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::filesystem::path out_dir(const std::string& lattice) {
    std::error_code ec;
    std::filesystem::path base = std::filesystem::current_path(ec);
    for (std::filesystem::path p = base; !p.empty(); p = p.parent_path()) {
        if (std::filesystem::exists(p / "CMakeCache.txt", ec)) {
            base = p;
            break;
        }
        if (p == p.parent_path()) break;
    }
    const std::filesystem::path d = base / "test-output" / "lattice_modules" / lattice;
    std::filesystem::create_directories(d, ec);
    return d;
}

std::string join(const std::vector<std::string>& lines) {
    std::string s;
    for (const std::string& l : lines) s += l + "\n";
    return s;
}

const char* const kRhoLines[3] = {"float s = f.pop[0];", "for (int k = 1; k < Q; k++) s = s + f.pop[k];", "f.rho = s + 1.0f;"};

struct Sums {
    const char* name;
    std::vector<std::string> j;
};

const std::vector<Sums>& sums() {
    static const std::vector<Sums> s = {
        {"d2q9",
         {"f.j[0] = f.pop[1] - f.pop[2] + f.pop[5] - f.pop[6] + f.pop[7] - f.pop[8];",
          "f.j[1] = f.pop[3] - f.pop[4] + f.pop[5] - f.pop[6] + f.pop[8] - f.pop[7];"}},
        {"d3q15",
         {"f.j[0] = f.pop[1] - f.pop[2] + f.pop[7] - f.pop[8] + f.pop[9] - f.pop[10] + f.pop[11] - f.pop[12] + f.pop[14] - f.pop[13];",
          "f.j[1] = f.pop[3] - f.pop[4] + f.pop[7] - f.pop[8] + f.pop[9] - f.pop[10] + f.pop[12] - f.pop[11] + f.pop[13] - f.pop[14];",
          "f.j[2] = f.pop[5] - f.pop[6] + f.pop[7] - f.pop[8] + f.pop[10] - f.pop[9] + f.pop[11] - f.pop[12] + f.pop[13] - f.pop[14];"}},
        {"d3q19",
         {"f.j[0] = f.pop[1] - f.pop[2] + f.pop[7] - f.pop[8] + f.pop[9] - f.pop[10] + f.pop[13] - f.pop[14] + f.pop[15] - f.pop[16];",
          "f.j[1] = f.pop[3] - f.pop[4] + f.pop[7] - f.pop[8] + f.pop[11] - f.pop[12] + f.pop[14] - f.pop[13] + f.pop[17] - f.pop[18];",
          "f.j[2] = f.pop[5] - f.pop[6] + f.pop[9] - f.pop[10] + f.pop[11] - f.pop[12] + f.pop[16] - f.pop[15] + f.pop[18] - f.pop[17];"}},
        {"d3q27",
         {"f.j[0] = f.pop[1] - f.pop[2] + f.pop[7] - f.pop[8] + f.pop[9] - f.pop[10] + f.pop[13] - f.pop[14] + f.pop[15] - f.pop[16] + f.pop[19] - f.pop[20] + "
          "f.pop[21] - f.pop[22] + f.pop[23] - f.pop[24] + f.pop[26] - f.pop[25];",
          "f.j[1] = f.pop[3] - f.pop[4] + f.pop[7] - f.pop[8] + f.pop[11] - f.pop[12] + f.pop[14] - f.pop[13] + f.pop[17] - f.pop[18] + f.pop[19] - f.pop[20] + "
          "f.pop[21] - f.pop[22] + f.pop[24] - f.pop[23] + f.pop[25] - f.pop[26];",
          "f.j[2] = f.pop[5] - f.pop[6] + f.pop[9] - f.pop[10] + f.pop[11] - f.pop[12] + f.pop[16] - f.pop[15] + f.pop[18] - f.pop[17] + f.pop[19] - f.pop[20] + "
          "f.pop[22] - f.pop[21] + f.pop[23] - f.pop[24] + f.pop[25] - f.pop[26];"}},
    };
    return s;
}

const std::vector<std::string> kVelocity3 = {
    "if (!f.prescribed) {",
    "    f.u[0] = f.j[0] / f.rho + F[0] / (2.0f * f.rho);",
    "    f.u[1] = f.j[1] / f.rho + F[1] / (2.0f * f.rho);",
    "    f.u[2] = f.j[2] / f.rho + F[2] / (2.0f * f.rho);",
    "}"};
const std::vector<std::string> kVelocityNoForce3 = {
    "if (!f.prescribed) {",
    "    f.u[0] = f.j[0] / f.rho;",
    "    f.u[1] = f.j[1] / f.rho;",
    "    f.u[2] = f.j[2] / f.rho;",
    "}"};
const std::vector<std::string> kVelocity2 = {
    "f.u[2] = 0.0f;",
    "if (!f.prescribed) {",
    "    f.u[0] = f.j[0] / f.rho + F[0] / (2.0f * f.rho);",
    "    f.u[1] = f.j[1] / f.rho + F[1] / (2.0f * f.rho);",
    "}"};
const std::vector<std::string> kVelocityNoForce2 = {
    "f.u[2] = 0.0f;",
    "if (!f.prescribed) {",
    "    f.u[0] = f.j[0] / f.rho;",
    "    f.u[1] = f.j[1] / f.rho;",
    "}"};
const std::vector<std::string> kEquilibrium = {
    "const float uu = f.u[0] * f.u[0] + f.u[1] * f.u[1] + f.u[2] * f.u[2];",
    "const float C = -3.0f * uu;",
    "const float D0 = f.rho - 1.0f;",
    "for (int k = 0; k < Q; k++) {",
    "    const float B = 3.0f * (CX[k] * f.u[0] + CY[k] * f.u[1] + CZ[k] * f.u[2]);",
    "    const float A = W[k] * f.rho;",
    "    f.feq[k] = A * (0.5f * (B * B + C) + B) + W[k] * D0;",
    "}"};

}

TEST_CASE("module files equal the rendering") {
    const std::span<const std::string_view> files = md::lattice_module_files();
    REQUIRE(files.size() == kFiles.size());
    for (std::size_t i = 0; i < kFiles.size(); ++i) CHECK(files[i] == kFiles[i]);

    for (const char* name : {"d2q9", "d3q15", "d3q19", "d3q27"}) {
        const turbolbm::Lattice& L = turbolbm::lattice(name);
        for (const std::string_view file : kFiles) {
            INFO("modules/lattice/" << std::string(name) << "/" << std::string(file));
            const std::filesystem::path p = std::filesystem::path(TURBOLBM_SOURCE_DIR) / "modules" / "lattice" / name / std::string(file);
            std::string rendered;
            REQUIRE_NOTHROW(rendered = md::lattice_module_text(L, file));
            const std::string on_disk = read_bytes(p);
            const bool same = on_disk == rendered;
            if (!same) {
                const std::filesystem::path o = out_dir(name) / std::string(file);
                std::ofstream(o, std::ios::binary) << rendered;
                MESSAGE("rendering written to " << o.string());
            }
            CHECK(same);
            CHECK(rendered.find('\r') == std::string::npos);
            CHECK((!rendered.empty() && rendered.back() == '\n'));
        }
    }

    for (const char* name : {"d2q5", "d3q7"}) {
        INFO("scalar lattice " << std::string(name));
        for (const std::string_view file : kFiles) {
            try {
                (void)md::lattice_module_text(turbolbm::lattice(name), file);
                FAIL("a scalar lattice was rendered");
            } catch (const turbolbm::Error& e) {
                CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
            }
        }
    }
    try {
        (void)md::lattice_module_text(turbolbm::lattice("d2q9"), "collide.clh");
        FAIL("an unknown file was rendered");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
    }
}

TEST_CASE("momentum sums") {
    for (const Sums& s : sums()) {
        const turbolbm::Lattice& L = turbolbm::lattice(s.name);
        INFO("lattice " << std::string(s.name));
        REQUIRE(s.j.size() == static_cast<std::size_t>(L.dim));

        std::vector<std::string> moments(kRhoLines, kRhoLines + 3);
        moments.insert(moments.end(), s.j.begin(), s.j.end());
        if (L.dim == 2) moments.push_back("f.j[2] = 0.0f;");
        CHECK(md::lattice_module_text(L, "moments.clh") == join(moments));

        const bool two = L.dim == 2;
        CHECK(md::lattice_module_text(L, "velocity.clh") == join(two ? kVelocity2 : kVelocity3));
        CHECK(md::lattice_module_text(L, "velocity_noforce.clh") == join(two ? kVelocityNoForce2 : kVelocityNoForce3));
        CHECK(md::lattice_module_text(L, "equilibrium.clh") == join(kEquilibrium));
    }
}

TEST_CASE("A1 lattice modules") {
    md::ModuleRegistry reg;
    REQUIRE_NOTHROW(reg.load_tree(turbolbm_m08::modules_root()));
    const std::vector<std::string> names = reg.names();
    for (const char* n : {"lattice.d2q9", "lattice.d3q15", "lattice.d3q19", "lattice.d3q27"}) CHECK(std::find(names.begin(), names.end(), n) != names.end());

    const md::Module* ref = reg.find("lattice.d3q19");
    REQUIRE(ref != nullptr);
    for (const char* lat : {"d2q9", "d3q15", "d3q27"}) {
        const std::string mname = std::string("lattice.") + lat;
        INFO("module " << mname);
        const md::Module* m = reg.find(mname);
        REQUIRE(m != nullptr);
        CHECK(m->name == mname);
        CHECK(m->requires_ == ref->requires_);
        CHECK(m->conflicts.empty());
        CHECK(m->conflicts == ref->conflicts);
        CHECK(m->provides == ref->provides);
        CHECK(m->generator == ref->generator);
        CHECK(m->params.empty());
        CHECK(m->fields.empty());
        CHECK(m->celltypes.empty());
        CHECK(m->uses.empty());
        CHECK(m->passes.empty());
        CHECK(m->lagrangian.empty());
        CHECK(m->state.empty());

        REQUIRE(m->sets.size() == 1);
        REQUIRE(ref->sets.size() == 1);
        CHECK(m->sets[0].name == "f");
        CHECK(m->sets[0].lattice == lat);
        CHECK(m->sets[0].elem == md::Elem::f32);
        CHECK(std::get<double>(m->sets[0].reference) == 1.0);
        CHECK(m->sets[0].name == ref->sets[0].name);
        CHECK(m->sets[0].elem == ref->sets[0].elem);
        CHECK(m->sets[0].reference == ref->sets[0].reference);

        REQUIRE(m->fragments.size() == 4);
        REQUIRE(ref->fragments.size() == 4);
        for (std::size_t i = 0; i < 4; ++i) {
            const md::FragmentDecl& a = m->fragments[i];
            const md::FragmentDecl& b = ref->fragments[i];
            INFO("fragment " << b.id);
            std::string id = b.id;
            id.replace(id.find("d3q19"), 5, lat);
            CHECK(a.id == id);
            CHECK(a.stage == b.stage);
            CHECK(a.set == "f");
            CHECK(a.set == b.set);
            CHECK(a.file == b.file);
            CHECK(a.when == b.when);
            CHECK(a.flavours == b.flavours);
            CHECK(a.after == b.after);
            CHECK(a.before == b.before);
            REQUIRE(a.reads.size() == b.reads.size());
            REQUIRE(a.writes.size() == b.writes.size());
            for (std::size_t r = 0; r < a.reads.size(); ++r) CHECK(a.reads[r].text == b.reads[r].text);
            for (std::size_t r = 0; r < a.writes.size(); ++r) CHECK(a.writes[r].text == b.writes[r].text);
        }
        for (const char* f : {"moments.clh", "velocity.clh", "velocity_noforce.clh", "equilibrium.clh"}) CHECK(m->fragment_text.count(f) == 1);
    }

    const md::Module* d2 = reg.find("lattice.d2q9");
    REQUIRE(d2 != nullptr);
    CHECK(d2->provides == std::vector<std::string>{"moments:f", "velocity:f", "equilibrium:f"});
    REQUIRE(d2->fragments.size() == 4);
    CHECK(d2->fragments[1].when == std::optional<std::string>("force:f"));
    CHECK(d2->fragments[2].when == std::optional<std::string>("!force:f"));
    CHECK(d2->fragments[0].when == std::nullopt);
    CHECK(d2->fragments[3].when == std::nullopt);
}

TEST_CASE("A1 lattice modules: two lattices in one model are refused with E_CONFLICT") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d2q9", "lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.flavours = {md::Flavour::lean};
    cfg.block = md::BlockGeometry{{8, 6, 1}, {false, false, false}, 0};
    cfg.params["omega"] = md::ParamValue{{1.7}, false};
    try {
        (void)md::assemble(reg, cfg);
        FAIL("assemble accepted two lattice modules");
    } catch (const md::AssemblyError& e) {
        CHECK(e.code() == md::ErrorCode::E_CONFLICT);
    }
}

TEST_CASE("module text refuses another sound speed") {
    const turbolbm::Lattice& ref = turbolbm::lattice("d3q19");
    turbolbm::Lattice copy = ref;
    copy.cs2 = 0.25;
    for (const std::string_view file : md::lattice_module_files()) {
        INFO("file " << std::string(file));
        try {
            (void)md::lattice_module_text(copy, file);
            FAIL("a lattice with cs2 = 0.25 was rendered");
        } catch (const turbolbm::Error& e) {
            CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        }
    }
    CHECK_NOTHROW((void)md::lattice_module_text(ref, "equilibrium.clh"));
}
