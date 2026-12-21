#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/access.hpp"
#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/registry.hpp"
#include "model/assembler/front_end.hpp"
#include "model/gen_streaming/init.hpp"
#include "model/program/program.hpp"
#include "model/registry/registry.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

ModelConfig config(const char* streaming, WallMode wall, Elem storage) {
    ModelConfig c;
    c.modules = {"lattice.d3q19", streaming, "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    c.storage["f"] = storage;
    c.wall = wall;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = ParamValue{{1.7}, false};
    c.f16s = F16sVariant::software;
    return c;
}

ModuleRegistry load() {
    ModuleRegistry r;
    r.load_tree(turbolbm_m08::modules_root());
    return r;
}

using turbolbm::test::split_lines;
using turbolbm::test::trim;
using turbolbm::test::count_of;

const std::string kProto = "static inline void f_feq_from_moments(const float rho, const float u[3], float feq[19]);";

struct Region {
    std::vector<std::string> lines;
    std::size_t first = 0;
};
Region fused_region(const std::string& text) {
    const std::vector<std::string> all = split_lines(text);
    std::size_t a = all.size(), b = all.size();
    for (std::size_t i = 0; i < all.size(); ++i) {
        if (a == all.size() && all[i].rfind("KERNEL void fused_main_lean(", 0) == 0) a = i;
        if (trim(all[i]) == kProto) {
            b = i;
            break;
        }
    }
    REQUIRE(a < all.size());
    REQUIRE(b < all.size());
    REQUIRE(a + 1 < b);
    --b;
    Region r;
    r.first = a + 1;
    r.lines.assign(all.begin() + static_cast<std::ptrdiff_t>(a), all.begin() + static_cast<std::ptrdiff_t>(b));
    return r;
}

bool reads_lattice(const PassAccess& p, const std::string& field, const std::string& part) {
    for (const FieldUse& u : p.uses)
        if (!u.write && u.field == field && u.part == part && u.where.neighbours && u.where.offsets.size() == 18u) return true;
    return false;
}

const PassAccess* find_pass(const ProgramAccess& pa, const std::string& name) {
    for (const PassAccess& p : pa.passes)
        if (p.name == name) return &p;
    return nullptr;
}

}

TEST_CASE("assembled reference: same fragments, two copies, no tag kernel, E_PROVIDER_COUNT when both modules are enabled") {
    const ModuleRegistry reg = load();
    for (const Elem storage : {Elem::f32, Elem::f16s})
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            INFO("storage " << std::string(storage == Elem::f32 ? "f32" : "f16s software") << ", wall mode " << std::string(wall == WallMode::one_step ? "one_step" : "implicit"));
            const ModelConfig cin = config("streaming.inplace", wall, storage), cref = config("streaming.two_array", wall, storage);
            const ProgramSource in = assemble(reg, cin), ref = assemble(reg, cref);

            std::vector<std::string> names;
            for (const KernelInfo& k : ref.kernels) names.push_back(k.name);
            CHECK(names == std::vector<std::string>{"fused_main_lean", "fused_main_writing", "init_f", "view_incoming_f", "view_outgoing_f", "write_incoming_f", "refile_f", "activate_f", "prepare_f"});
            REQUIRE(ref.kernels.size() == 9);
            CHECK(ref.kernels[2].instance == "init");
            CHECK(ref.kernels[3].instance == "view");
            CHECK(ref.kernels[4].instance == "view");
            CHECK(ref.kernels[5].instance == "view");
            CHECK(ref.kernels[6].instance == "view");
            CHECK(ref.kernels[7].instance == "view");
            CHECK(ref.kernels[8].instance == "prepare");
            CHECK(count_of(ref.text, "tag_wall_adjacent") == 0);
            CHECK(count_of(ref.text, "wall_adjacent") == 0);
            CHECK(count_of(in.text, "tag_wall_adjacent") > 0);

            CHECK(count_of(ref.text, "if (f_is_updated(c)) f_load_in(n, xyz, parity_f, pop_f, fld_celltype, pop);") == 1);
            CHECK(count_of(in.text, "if (f_is_updated(c)) f_load_in(n, xyz, parity_f, pop_f, pop);") == 1);

            const ModelRegistry mref = build_registry(resolve(reg, cref.modules), cref);
            const ModelRegistry min = build_registry(resolve(reg, cin.modules), cin);
            REQUIRE(mref.fields.find("f") != nullptr);
            REQUIRE(min.fields.find("f") != nullptr);
            CHECK(mref.fields.find("f")->copies == 2u);
            CHECK(min.fields.find("f")->copies == 1u);
            CHECK(mref.fields.bytes_per_cell() == min.fields.bytes_per_cell() + 19u * elem_bytes(storage));

            const Region ri = fused_region(in.text), rr = fused_region(ref.text);
            REQUIRE(ri.lines.size() == rr.lines.size());
            std::size_t differing = 0, load_calls = 0;
            for (std::size_t i = 0; i < ri.lines.size(); ++i) {
                if (ri.lines[i] == rr.lines[i]) continue;
                ++differing;
                const std::string a = trim(ri.lines[i]), b = trim(rr.lines[i]);
                INFO("line " << i << " of the fused kernels: '" << a << "' against '" << b << "'");
                const auto oi = in.lines.lookup(static_cast<std::uint32_t>(ri.first + i));
                const auto orr = ref.lines.lookup(static_cast<std::uint32_t>(rr.first + i));
                REQUIRE(oi.has_value());
                REQUIRE(orr.has_value());
                CHECK(oi->first.file == "gen:streaming.inplace");
                CHECK(orr->first.file == "gen:streaming.two_array");
                if (a.find("f_load_in(") != std::string::npos) {
                    ++load_calls;
                    CHECK(a == "f_load_in(n, xyz, parity_f, pop_f, f.pop);");
                    CHECK(b == "f_load_in(n, xyz, parity_f, pop_f, fld_celltype, f.pop);");
                } else {
                    std::string b_as_inplace = b;
                    for (std::size_t at = b_as_inplace.find("streaming.two_array"); at != std::string::npos; at = b_as_inplace.find("streaming.two_array"))
                        b_as_inplace.replace(at, 19, "streaming.inplace");
                    CHECK(a == b_as_inplace);
                }
            }
            CHECK(load_calls == 2u);
            CHECK(differing >= 2u);

            ModelConfig both = cref;
            both.modules.push_back("streaming.inplace");
            try {
                (void)assemble(reg, both);
                FAIL("assemble accepted two streaming modules");
            } catch (const AssemblyError& e) {
                CHECK((e.code() == ErrorCode::E_PROVIDER_COUNT));
                CHECK(std::string(e.what()).find("2 providers, need 1") != std::string::npos);
            }
        }
}

TEST_CASE("access records of the reference: the fused pass reads the kinds at the lattice stencil in both wall modes, init reads kind, rho and u") {
    const ModuleRegistry reg = load();
    for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
        INFO("wall mode " << std::string(wall == WallMode::one_step ? "one_step" : "implicit"));
        const ProgramAccess ref = program_access(reg, config("streaming.two_array", wall, Elem::f32));
        const PassAccess* fused = find_pass(ref, "main");
        const PassAccess* init = find_pass(ref, "init");
        REQUIRE(fused != nullptr);
        REQUIRE(init != nullptr);
        CHECK(find_pass(ref, "wall_adjacent_tag") == nullptr);
        CHECK(fused->fused);
        CHECK(reads_lattice(*fused, "celltype", "kind"));
        CHECK(reads_lattice(*init, "celltype", "kind"));
        CHECK(reads_lattice(*init, "rho", ""));
        CHECK(reads_lattice(*init, "u", ""));
        CHECK(init->phases == std::vector<PassPhase>{PassPhase::finalise});

        const ProgramAccess in = program_access(reg, config("streaming.inplace", wall, Elem::f32));
        const PassAccess* in_fused = find_pass(in, "main");
        REQUIRE(in_fused != nullptr);
        CHECK(reads_lattice(*in_fused, "celltype", "kind") == (wall == WallMode::one_step));
        CHECK(find_pass(in, "wall_adjacent_tag") != nullptr);
    }
}

TEST_CASE("InitFault of production_hooks reaches the initial store: implicit loses exactly the second generation, one_step is unchanged, both generators") {
    const ModuleRegistry reg = load();
    struct Lat { const char* module; std::array<std::uint32_t, 3> owned; std::size_t q; };
    const Lat lats[] = {{"lattice.d3q19", {8, 6, 4}, 19}, {"lattice.d2q9", {8, 6, 1}, 9}};
    for (const Lat& L : lats)
        for (const char* gen : {"streaming.inplace", "streaming.two_array"})
            for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
                INFO(std::string(L.module) << " " << std::string(gen) << " " << std::string(wall == WallMode::one_step ? "one_step" : "implicit"));
                ModelConfig cfg = config(gen, wall, Elem::f32);
                cfg.modules[0] = L.module;
                cfg.block = BlockGeometry{L.owned, {false, false, false}, 0};
                const auto fe = make_front_end(cfg);
                const std::string none = assemble_with(reg, cfg, production_hooks(*fe, InitFault::none)).text;
                const std::string flt = assemble_with(reg, cfg, production_hooks(*fe, InitFault::no_second_generation)).text;
                if (wall == WallMode::one_step) {
                    CHECK(flt == none);
                    continue;
                }
                CHECK(flt != none);
                const std::vector<std::string> a = split_lines(none), b = split_lines(flt);
                const std::size_t per_k = std::string(gen) == "streaming.inplace" ? 4u : 3u;
                REQUIRE(a.size() == b.size() + (L.q - 1) * per_k);
                std::size_t store_at = a.size();
                for (std::size_t i = 0; i < a.size(); ++i)
                    if (trim(a[i]) == "f_store_out(n, xyz, 1u, pop_f, fld_celltype, v);") store_at = i;
                REQUIRE(store_at < a.size());
                std::size_t j = 0, removed = 0, branches = 0;
                for (std::size_t i = 0; i < a.size(); ++i) {
                    if (j < b.size() && a[i] == b[j]) {
                        ++j;
                        continue;
                    }
                    ++removed;
                    CHECK(i > store_at);
                    if (trim(a[i]).rfind("if (f_is_wall_like(", 0) == 0) ++branches;
                }
                CHECK(j == b.size());
                CHECK(removed == (L.q - 1) * per_k);
                CHECK(branches == L.q - 1);
            }
}
