#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "base/error.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/order.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/force_pass.hpp"
#include "model/program/host_finalise.hpp"
#include "model/program/program.hpp"
#include "model/registry/registry.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

struct V {
    const char* lat;
    const char* streaming;
    bool body_ids, moving, pressure, local, ibb;
};

ModelConfig config(const V& v, bool fwall, BlockGeometry block = {}) {
    ModelConfig c;
    const std::string lat = v.lat;
    c.modules = {"lattice." + lat, v.streaming, "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    if (v.moving) c.modules.push_back("boundary.moving_wall");
    if (v.local) c.modules.push_back("boundary.wall_density_local");
    if (v.pressure) c.modules.push_back("boundary.pressure");
    if (v.ibb) c.modules.push_back("boundary.interpolated");
    c.modules.push_back("observe.force");
    if (v.body_ids) c.modules.push_back("observe.body_ids");
    if (fwall) c.modules.push_back("observe.force_wall");
    c.storage["f"] = Elem::f32;
    c.wall = WallMode::one_step;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = block.owned[0] != 0 ? block : (lat == "d2q9" ? BlockGeometry{{12, 10, 1}, {false, false, false}, 0} : BlockGeometry{{8, 6, 4}, {false, false, false}, 0});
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

using turbolbm::test::count_of;
using turbolbm::test::find_kernel;

std::string without_kernel(const std::string& text, const std::string& name, std::size_t& removed) {
    std::string out;
    removed = 0;
    bool in = false;
    std::size_t b = 0;
    while (b < text.size()) {
        std::size_t e = text.find('\n', b);
        const std::string line = text.substr(b, e == std::string::npos ? std::string::npos : e + 1 - b);
        const std::size_t f = line.find_first_not_of(" \t");
        const std::string t = f == std::string::npos ? std::string() : line.substr(f);
        if (t.rfind("KERNEL void " + name + "(", 0) == 0) in = true;
        else if (in && (t.rfind("KERNEL void ", 0) == 0 || t.rfind("/* ==== kernel ", 0) == 0)) in = false;
        if (in) ++removed;
        else out += line;
        if (e == std::string::npos) break;
        b = e + 1;
    }
    return out;
}

std::string first_diff(const std::string& a, const std::string& b) {
    std::size_t i = 0, line = 1;
    while (i < a.size() && i < b.size() && a[i] == b[i]) {
        if (a[i] == '\n') ++line;
        ++i;
    }
    const auto grab = [&](const std::string& s) {
        const std::size_t st = s.rfind('\n', i == 0 ? 0 : i - 1);
        const std::size_t from = st == std::string::npos ? 0 : st + 1;
        return s.substr(from, s.find('\n', from) - from);
    };
    return "line " + std::to_string(line) + ": '" + grab(a) + "' vs '" + grab(b) + "'";
}

const std::vector<V>& variants() {
    static const std::vector<V> v = {
        {"d3q19", "streaming.inplace", false, false, false, false, false},
        {"d3q19", "streaming.inplace", true, false, false, false, false},
        {"d2q9", "streaming.inplace", true, true, true, true, false},
        {"d2q9", "streaming.two_array", true, true, true, false, false},
        {"d3q19", "streaming.two_array", false, true, false, true, false},
        {"d2q9", "streaming.inplace", true, true, false, false, true},
        {"d3q19", "streaming.inplace", false, true, true, true, true},
    };
    return v;
}

std::string label(const V& v) {
    return std::string(v.lat) + " " + v.streaming + (v.body_ids ? " ids" : " mask") + (v.moving ? " moving" : "") + (v.pressure ? " pressure" : "") + (v.local ? " local" : "") + (v.ibb ? " ibb" : "");
}

void put(std::vector<std::byte>& ct, std::size_t width, std::uint64_t n, std::uint32_t code) { std::memcpy(&ct[static_cast<std::size_t>(n) * width], &code, width); }

}

TEST_CASE("the program with observe.force_wall minus fwall_f is the program without it; one KERNEL void force_; placement") {
    const ModuleRegistry reg = load();
    for (const V& v : variants()) {
        INFO(label(v));
        const ProgramSource with = assemble(reg, config(v, true));
        const ProgramSource without = assemble(reg, config(v, false));
        std::size_t removed = 0;
        const std::string stripped = without_kernel(with.text, "fwall_f", removed);
        CHECK(removed > 10);
        INFO("first difference: " << first_diff(stripped, without.text));
        CHECK(stripped == without.text);
        CHECK(count_of(with.text, "KERNEL void force_") == 1);
        CHECK(count_of(with.text, "KERNEL void fwall_f(") == 1);
        CHECK(count_of(without.text, "fwall_") == 0);
        std::vector<std::string> nw, nwo;
        for (const KernelInfo& k : with.kernels)
            if (k.name != "fwall_f") nw.push_back(k.name);
        for (const KernelInfo& k : without.kernels) nwo.push_back(k.name);
        CHECK(nw == nwo);
        CHECK(with.kernels.size() == without.kernels.size() + 1);
        CHECK(with.text.find("KERNEL void fwall_f(") > with.text.find("KERNEL void force_f("));
    }
}

TEST_CASE("KernelInfo of fwall_f: role view, shape linear, the argument order of DN; has_fwall") {
    const ModuleRegistry reg = load();
    for (const V& v : variants()) {
        INFO(label(v));
        const ProgramSource ps = assemble(reg, config(v, true));
        const KernelInfo* fw = find_kernel(ps, "fwall_f");
        const KernelInfo* ff = find_kernel(ps, "force_f");
        REQUIRE(fw != nullptr);
        REQUIRE(ff != nullptr);
        CHECK(fw->role == KernelRole::view);
        CHECK(fw->instance == "view");
        CHECK(fw->shape == LaunchShape::linear);
        std::vector<std::string> fnames;
        for (const KernelArg& a : ff->args) fnames.push_back(a.name);
        const auto pop = std::find(fnames.begin(), fnames.end(), "pop_f");
        const auto par = std::find(fnames.begin(), fnames.end(), "parity_f");
        REQUIRE(pop != fnames.end());
        REQUIRE(par != fnames.end());
        std::vector<std::string> want = {"red_part", "pop_f"};
        want.insert(want.end(), pop + 1, par);
        for (const char* s : {"parity_f", "sp_force_cells_list", "sp_force_cells_count", "fw_bodies", "fw_nbody", "fp_ox", "fp_oy", "fp_oz", "fp_sf"}) want.push_back(s);
        std::vector<std::string> got;
        for (const KernelArg& a : fw->args) got.push_back(a.name);
        CHECK(got == want);
        CHECK(std::find(got.begin(), got.end(), "fld_celltype") != got.end());
        if (v.ibb) CHECK(std::find(got.begin(), got.end(), "fld_ibb_q") != got.end());
        if (v.body_ids) CHECK(std::find(got.begin(), got.end(), "fld_body_id") != got.end());
        for (const KernelArg& a : fw->args) {
            INFO("argument " << a.name);
            if (a.name == "sp_force_cells_list") {
                CHECK(a.src.kind == ArgSource::Kind::sparse_list);
                CHECK(a.src.name == "force_cells");
            } else if (a.name == "sp_force_cells_count") {
                CHECK(a.src.kind == ArgSource::Kind::sparse_count);
                CHECK(a.src.name == "force_cells");
            } else if (a.name == "red_part" || a.name == "fw_bodies") {
                CHECK(a.src.kind == ArgSource::Kind::output);
            }
            for (const KernelArg& b : ff->args)
                if (b.name == a.name && a.name != "red_part") {
                    CHECK(static_cast<int>(a.src.kind) == static_cast<int>(b.src.kind));
                    CHECK(a.src.name == b.src.name);
                    CHECK(static_cast<int>(a.type) == static_cast<int>(b.type));
                }
        }
    }
    for (const bool m : {true, false}) {
        const ModelConfig cfg = config(variants()[2], m);
        const ActiveSet active = resolve(reg, cfg);
        const ModelRegistry mreg = build_registry(active, cfg);
        const std::unique_ptr<KernelFrontEnd> fe = make_front_end(cfg);
        const AssemblerHooks hooks = production_hooks(*fe);
        ProgramPlan plan{cfg, active, mreg, {}, {}};
        PlanExtra extra;
        build_plan(reg, hooks, plan, extra);
        order_fragments(reg, plan, extra);
        fill_usage(plan, extra);
        CHECK(has_fwall(plan, "f") == m);
        CHECK_FALSE(has_fwall(plan, "g"));
    }
}

TEST_CASE("the rule list force_cells equals a brute-force set") {
    const ModuleRegistry reg = load();
    struct G { const char* lat; std::array<std::uint32_t, 3> n; bool split_x; unsigned seed; };
    const std::vector<G> grids = {{"d2q9", {8, 6, 1}, false, 1}, {"d3q19", {6, 6, 4}, false, 2}, {"d3q19", {6, 5, 1}, false, 3}, {"d2q9", {8, 6, 1}, true, 4}, {"d3q19", {6, 5, 4}, true, 5}};
    for (const G& gr : grids) {
        INFO(std::string(gr.lat) << " " << gr.n[0] << "x" << gr.n[1] << "x" << gr.n[2] << std::string(gr.split_x ? " split x" : " periodic"));
        const V v{gr.lat, "streaming.inplace", false, true, true, false, false};
        const BlockGeometry block{gr.n, {gr.split_x, false, false}, gr.split_x ? 1u : 0u};
        const ModelConfig cfg = config(v, true, block);
        const ActiveSet active = resolve(reg, cfg);
        const ModelRegistry mreg = build_registry(active, cfg);
        const BitGroup* kind = mreg.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        const std::size_t width = elem_bytes(mreg.celltypes.elem());
        const std::uint64_t N = block.cells_padded();
        const std::array<std::uint32_t, 3> pad = block.pad();
        std::vector<std::byte> ct(static_cast<std::size_t>(N) * width);
        std::vector<int> k(static_cast<std::size_t>(N), 0);
        std::uint32_t s = gr.seed * 2654435761u;
        const char* names[4] = {"fluid", "wall", "moving_wall", "pressure"};
        for (std::uint64_t n = 0; n < N; ++n) {
            s = s * 1664525u + 1013904223u;
            const std::uint32_t r = (s >> 24) % 100;
            int kk = r < 12 ? 1 : (r < 18 ? 2 : (r < 22 ? 3 : 0));
            const std::array<std::uint32_t, 3> c = block.coords(n);
            if (gr.split_x && (c[0] < pad[0] || c[0] >= pad[0] + gr.n[0])) kk = (c[1] % 2 == 0) ? 1 : 0;
            k[static_cast<std::size_t>(n)] = kk;
            put(ct, width, n, kind->code(names[kk]));
        }
        const turbolbm::Lattice& lat = turbolbm::lattice(gr.lat);
        std::vector<std::uint64_t> want;
        for (std::uint64_t n = 0; n < N; ++n) {
            const std::array<std::uint32_t, 3> c = block.coords(n);
            bool owned = true;
            for (std::size_t a = 0; a < 3; ++a) owned = owned && c[a] >= pad[a] && c[a] < pad[a] + gr.n[a];
            if (!owned || k[static_cast<std::size_t>(n)] != 0) continue;
            bool near = false;
            for (int i = 1; i < lat.q && !near; ++i) {
                std::array<std::int64_t, 3> m{};
                for (std::size_t a = 0; a < 3; ++a) {
                    const std::int64_t e = lat.c[static_cast<std::size_t>(i)][a];
                    if (pad[a] == 0) m[a] = ((static_cast<std::int64_t>(c[a]) + e) % gr.n[a] + gr.n[a]) % gr.n[a];
                    else m[a] = static_cast<std::int64_t>(c[a]) + e;
                }
                const int nk = k[static_cast<std::size_t>(block.index(static_cast<std::uint32_t>(m[0]), static_cast<std::uint32_t>(m[1]), static_cast<std::uint32_t>(m[2])))];
                near = nk == 1 || nk == 2;
            }
            if (near) want.push_back(n);
        }
        const std::size_t ufield = static_cast<std::size_t>(N) * 4;
        const FieldBytes field = [&](std::string_view name) {
            std::vector<std::byte> b(name == "u" ? ufield * 3 : (name == "rho" ? ufield : ufield * 3));
            if (name == "rho") {
                const float one = 1.0f;
                for (std::size_t i = 0; i < static_cast<std::size_t>(N); ++i) std::memcpy(&b[i * 4], &one, 4);
            }
            return b;
        };
        const FinaliseInput in{reg, active, mreg, cfg, std::span<const std::byte>(ct.data(), ct.size()), field};
        const FinaliseOutput out = host_finalise(in);
        const SparseList* fc = nullptr;
        for (const SparseList& l : out.sparse)
            if (l.field == "force_cells") fc = &l;
        REQUIRE(fc != nullptr);
        MESSAGE("entries " << fc->cells.size() << " (brute force " << want.size() << ")");
        CHECK(!want.empty());
        CHECK(fc->cells == want);
    }
}

TEST_CASE("manifest: requires observe.force, conflicts with body.moving") {
    const ModuleRegistry reg = load();
    const Module* m = reg.find("observe.force_wall");
    REQUIRE(m != nullptr);
    CHECK(m->requires_ == std::vector<std::string>{"observe.force"});
    CHECK(m->conflicts == std::vector<std::string>{"body.moving"});
    const V v{"d3q19", "streaming.inplace", true, true, false, false, false};
    ModelConfig moving = config(v, false);
    moving.modules.push_back("body.moving");
    CHECK_NOTHROW((void)resolve(reg, moving));
    moving.modules.push_back("observe.force_wall");
    bool refused = false;
    try {
        (void)resolve(reg, moving);
    } catch (const turbolbm::Error& e) {
        refused = true;
        const std::string w = e.what();
        INFO(w);
        CHECK(w.find("body.moving") != std::string::npos);
        CHECK(w.find("observe.force_wall") != std::string::npos);
    }
    CHECK(refused);
    ModelConfig no_force = config(v, true);
    no_force.modules.erase(std::find(no_force.modules.begin(), no_force.modules.end(), "observe.body_ids"));
    no_force.modules.erase(std::find(no_force.modules.begin(), no_force.modules.end(), "observe.force"));
    CHECK_THROWS_AS((void)resolve(reg, no_force), turbolbm::Error);
}
