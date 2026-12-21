#include "fixture_m12a.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <vector>

#include "model/collision/mrt.hpp"
#include "model/lattice/lattice.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/consumers.hpp"
#include "sim/scheduler/describe.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_test_m12a;
using Seq = std::vector<std::string>;

namespace {

struct Built {
    md::ModuleRegistry reg;
    md::ModelConfig cfg;
    md::ModelRegistry mreg;
    sm::Schedule sched;
};

Built make(md::WallMode wall, std::array<std::uint32_t, 3> owned, md::Elem storage, const std::vector<std::string>& halo = {}) {
    md::ModuleRegistry reg = load_modules();
    md::ModelConfig cfg = six_modules(wall, storage);
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{owned, {false, false, false}, 0};
    if (storage == md::Elem::f16s) cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "output.fields"};
    sm::Schedule sched = sm::make_schedule(sm::program_graph(reg, cfg), sm::ScheduleOptions{halo});
    sm::bind_kernels(sched, md::assemble(reg, cfg));
    md::ModelRegistry mreg = md::build_registry(md::resolve(reg, cfg.modules), cfg);
    return Built{std::move(reg), std::move(cfg), std::move(mreg), std::move(sched)};
}

std::string text_of_describe(const Built& b, const sm::DescribeContext& ctx = {}) { return sm::describe(b.sched, b.mreg, b.cfg, ctx); }

using turbolbm::test::lines_of;

std::size_t index_of_prefix(const std::vector<std::string>& v, const std::string& prefix, std::size_t from = 0) {
    for (std::size_t i = from; i < v.size(); ++i)
        if (v[i].rfind(prefix, 0) == 0) return i;
    return v.size();
}

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + v[i];
    return s;
}

const char* flavour_text(md::Flavour f) { return f == md::Flavour::lean ? "lean" : (f == md::Flavour::writing ? "writing" : "moments-only"); }

std::pair<std::string, bool> record_line(const sm::ScheduledPass& p) {
    std::string tail;
    for (std::size_t i = 0; i < p.parity.size(); ++i) tail += ", parity " + p.parity[i].set + "+" + std::to_string(static_cast<int>(p.parity[i].shift));
    if (p.role == sm::PassRole::exchange) {
        std::vector<std::string> parts;
        for (const sm::ExchangePart& e : p.exchange)
            parts.push_back(e.field + (e.part.empty() ? "" : ":" + e.part) + (e.mode == md::HaloMode::ddf ? " (ddf)" : " (read)"));
        return {"  exchange: " + join(parts) + tail, true};
    }
    std::string head = p.role == sm::PassRole::fused ? "  fused " + p.name + " (" + flavour_text(p.flavour) + "): " : "  pass " + p.name + ": ";
    const bool fixed = !p.reads.empty() && !p.writes.empty();
    return {head + "kernel " + p.kernel + ", domain " + p.domain + ", reads " + join(p.reads) + ", writes " + join(p.writes) + tail, fixed};
}

void check_records(const std::vector<std::string>& lines, std::size_t header_index, const std::vector<sm::ScheduledPass>& v) {
    REQUIRE(header_index < lines.size());
    REQUIRE(header_index + v.size() < lines.size() + 1);
    for (std::size_t i = 0; i < v.size(); ++i) {
        const auto [expected, fixed] = record_line(v[i]);
        CAPTURE(i);
        REQUIRE(header_index + 1 + i < lines.size());
        const std::string& got = lines[header_index + 1 + i];
        if (fixed) {
            if (v[i].role == sm::PassRole::fused && v[i].flavour == md::Flavour::moments_only) {
                CHECK(got.rfind("  fused " + v[i].name + " (", 0) == 0);
                CHECK(got.substr(got.find("): ") + 3) == expected.substr(expected.find("): ") + 3));
            } else {
                CHECK(got == expected);
            }
        } else {
            CHECK(got.rfind("  " + std::string(v[i].role == sm::PassRole::fused ? "fused " : "pass ") + v[i].name, 0) == 0);
            CHECK(got.find(": kernel " + v[i].kernel + ", domain " + v[i].domain + ", reads") != std::string::npos);
        }
        CHECK(got.rfind("  ", 0) == 0);
    }
}

std::string celltype_line(const md::ModelRegistry& m) {
    const md::CelltypeLayout& l = m.celltypes;
    std::string s = "cell types: ";
    s += l.elem() == md::Elem::u8 ? "u8" : (l.elem() == md::Elem::u16 ? "u16" : "u32");
    s += ", " + std::to_string(l.bits_used()) + " bits: ";
    std::vector<std::string> g;
    for (const md::BitGroup& b : l.groups()) g.push_back(b.name + " " + std::to_string(b.offset) + (b.width > 1 ? "-" + std::to_string(b.offset + b.width - 1) : ""));
    return s + join(g);
}

std::string fields_line(const md::ModelRegistry& m, const md::CelltypeLayout& l) {
    const md::MemoryReport r = m.fields.report(l);
    std::vector<std::string> f;
    for (const md::FieldRow& row : r.rows) f.push_back(row.name + " " + std::to_string(row.bytes_per_cell));
    return "fields: " + join(f) + "; total " + std::to_string(r.bytes_per_cell) + " bytes per cell";
}

md::ModelConfig mrt_config(double omega, std::optional<double> nu_bulk_ratio = std::nullopt) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.mrt.d3q19", "output.fields"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    md::MrtRates mr;
    mr.omega = omega;
    mr.nu_bulk_ratio = nu_bulk_ratio;
    cfg.params["mrt_q"] = md::ParamValue{md::mrt_collision_matrix(turbolbm::lattice("d3q19"), mr), false};
    return cfg;
}

}

TEST_CASE("describe: 16^3 unsplit, f32, one_step, software") {
    const Built b = make(md::WallMode::one_step, {16, 16, 16}, md::Elem::f32);
    const std::string text = text_of_describe(b);
    const std::vector<std::string> lines = lines_of(text);
    REQUIRE_FALSE(lines.empty());

    SUBCASE("the fixed description lines, as exact text") {
        CHECK(text.rfind("turbolbm schedule\n", 0) == 0);
        CHECK(contains(text, "\nmodel: lattice.d3q19, streaming.inplace, boundary.wall, collision.srt, force.uniform, output.fields; wall mode one_step; f16s accessor software\n"));
        CHECK(contains(text, "\nblock: owned 16x16x16, padded 16x16x16, halo 0"));
        CHECK(contains(text, ", index 32-bit, launch "));
        CHECK(contains(text, ", work group 64\n"));
        CHECK(contains(text, "\n" + celltype_line(b.mreg) + "\n"));
        CHECK(contains(text, "\nparity: f phase 0\n"));
        CHECK(contains(text, "\n" + fields_line(b.mreg, b.mreg.celltypes) + "\n"));
        CHECK(contains(text, "f 76"));
        CHECK(contains(text, "celltype 1"));
        CHECK(contains(text, "rho 4"));
        CHECK(contains(text, "u 12"));
        CHECK(contains(text, "; total 93 bytes per cell\n"));
        CHECK(contains(text, "\nstep class lean (flavour lean): 153 bytes per cell, 626688 bytes per step\n"));
        CHECK(contains(text, "\nstep class writing (flavour writing): 169 bytes per cell, 692224 bytes per step\n"));
        CHECK(contains(text, "\nwriting pinned by: none\n"));
        CHECK(contains(text, "\nconsumers: none\n"));
        CHECK(contains(text, "\nsnapshots and statistics: 0 bytes\n"));
        CHECK(contains(text, "\nexchange transport: none (one block)\n"));
        CHECK(text.back() == '\n');
    }
    SUBCASE("section headers in the order of behaviour 6") {
        const char* headers[] = {"turbolbm schedule", "model: ", "block: ", "cell types: ", "fields: ", "parity: ", "finalisation:", "step class lean (flavour lean): ",
                                 "step class writing (flavour writing): ", "writing pinned by: ", "consumers: ", "on demand:", "snapshots and statistics: ", "exchange transport: "};
        std::size_t at = 0;
        for (const char* h : headers) {
            CAPTURE(h);
            const std::size_t i = index_of_prefix(lines, h, at);
            REQUIRE(i < lines.size());
            if (std::string(h) != "turbolbm schedule") CHECK(i > at);
            at = i;
        }
        for (const char* h : {"finalisation:", "on demand:", "writing pinned by: ", "consumers: ", "exchange transport: "}) {
            const std::size_t first = index_of_prefix(lines, h);
            CHECK(index_of_prefix(lines, h, first + 1) == lines.size());
        }
    }
    SUBCASE("one line per record under finalisation, each step class and on demand") {
        const std::size_t fin = index_of_prefix(lines, "finalisation:");
        check_records(lines, fin, b.sched.setup);
        for (const sm::StepClass& c : b.sched.steps) {
            const std::size_t at = index_of_prefix(lines, "step class " + c.name + " (flavour ");
            REQUIRE(at < lines.size());
            check_records(lines, at, c.passes);
        }
        const std::size_t od = index_of_prefix(lines, "on demand:");
        check_records(lines, od, b.sched.moments);
        CHECK(lines[fin + 1 + b.sched.setup.size()].rfind("step class lean", 0) == 0);
        CHECK(lines[od + 1 + b.sched.moments.size()].rfind("snapshots and statistics: ", 0) == 0);
    }
    SUBCASE("the work group of the context is printed") {
        sm::DescribeContext ctx;
        ctx.work_group = 128;
        CHECK(contains(text_of_describe(b, ctx), ", work group 128\n"));
    }
    SUBCASE("two calls give equal text") {
        CHECK(text_of_describe(b) == text);
        CHECK(text_of_describe(b) == text_of_describe(b));
    }
}

TEST_CASE("describe: the traffic of a step follows the registry, implicit wall mode and the block size") {
    const Built b = make(md::WallMode::implicit, {8, 6, 4}, md::Elem::f32);
    const std::string text = text_of_describe(b);
    CHECK(contains(text, "\nstep class lean (flavour lean): 153 bytes per cell, 29376 bytes per step\n"));
    CHECK(contains(text, "\nstep class writing (flavour writing): 169 bytes per cell, 32448 bytes per step\n"));
    CHECK(contains(text, "\nmodel: lattice.d3q19, streaming.inplace, boundary.wall, collision.srt, force.uniform, output.fields; wall mode implicit; f16s accessor software\n"));
}

TEST_CASE("describe: f16s storage, 77 and 93 bytes per cell of a step") {
    const Built b = make(md::WallMode::one_step, {16, 16, 16}, md::Elem::f16s);
    const std::string text = text_of_describe(b);
    CHECK(contains(text, "\nstep class lean (flavour lean): 77 bytes per cell, 315392 bytes per step\n"));
    CHECK(contains(text, "\nstep class writing (flavour writing): 93 bytes per cell, 380928 bytes per step\n"));
    CHECK(contains(text, "\n" + fields_line(b.mreg, b.mreg.celltypes) + "\n"));
    CHECK(contains(text, "f 38"));
    CHECK(contains(text, "; total 55 bytes per cell\n"));
}

TEST_CASE("describe: consumers") {
    Built b = make(md::WallMode::one_step, {16, 16, 16}, md::Elem::f32);
    SUBCASE("one consumer: name, fields, start, every, share of the steps") {
        sm::Consumer probe;
        probe.name = "probe";
        probe.fields = {"rho"};
        probe.start = 0;
        probe.every = 10;
        const std::vector<sm::Consumer> cs = {probe};
        sm::DescribeContext ctx;
        ctx.consumers = cs;
        CHECK(contains(text_of_describe(b, ctx), "\nconsumers: probe fields rho start 0 every 10 (10.0 % of steps)\n"));
    }
    SUBCASE("the share has one decimal; a halo consumer ends with ' halo'; consumers are joined by '; '") {
        b = make(md::WallMode::one_step, {16, 16, 16}, md::Elem::f32, {"rho"});
        sm::Consumer a;
        a.name = "probe";
        a.fields = {"rho"};
        a.start = 0;
        a.every = 10;
        sm::Consumer v;
        v.name = "viz";
        v.fields = {"rho"};
        v.start = 2;
        v.every = 4;
        v.halo = true;
        sm::Consumer w;
        w.name = "thin";
        w.fields = {"rho"};
        w.start = 1;
        w.every = 3;
        const std::vector<sm::Consumer> cs = {a, v, w};
        sm::DescribeContext ctx;
        ctx.consumers = cs;
        const std::string text = text_of_describe(b, ctx);
        CHECK(contains(text, "\nconsumers: probe fields rho start 0 every 10 (10.0 % of steps); viz fields rho start 2 every 4 (25.0 % of steps) halo; thin fields rho start 1 every 3 (33.3 % of steps)\n"));
    }
}

TEST_CASE("describe: a pass that reads a derived field pins the writing flavour") {
    sm::PassNode p = step_pass("P");
    reads_own(p, "rho");
    const sm::Schedule s = sm::make_schedule(mock_graph({p}));
    REQUIRE(s.pins == Seq{"P"});
    md::ModuleRegistry reg = load_modules();
    const md::ModelConfig cfg = six_modules(md::WallMode::one_step);
    const md::ModelRegistry mreg = md::build_registry(md::resolve(reg, cfg.modules), cfg);
    CHECK(contains(sm::describe(s, mreg, cfg), "\nwriting pinned by: P\n"));
}

TEST_CASE("traffic_bytes_per_cell: the registry fields named in reads and writes, each once per list") {
    const md::ModuleRegistry reg = load_modules();
    const md::ModelConfig cfg = six_modules(md::WallMode::one_step);
    const md::ModelRegistry mreg = md::build_registry(md::resolve(reg, cfg.modules), cfg);

    sm::ScheduledPass p;
    p.name = "x";
    p.role = sm::PassRole::fused;
    SUBCASE("a lean step: f read and written, the cell type read") {
        p.reads = {"f", "celltype:kind"};
        p.writes = {"f"};
        CHECK(sm::traffic_bytes_per_cell(p, mreg) == 153);
    }
    SUBCASE("a writing step") {
        p.reads = {"f", "celltype:kind"};
        p.writes = {"f", "rho", "u"};
        CHECK(sm::traffic_bytes_per_cell(p, mreg) == 169);
    }
    SUBCASE("parts of one field count once per list") {
        p.reads = {"celltype:kind", "celltype:wall_adjacent", "celltype"};
        p.writes = {};
        CHECK(sm::traffic_bytes_per_cell(p, mreg) == 1);
    }
    SUBCASE("the same name twice counts once; reads and writes are separate lists") {
        p.reads = {"rho", "rho"};
        p.writes = {"rho", "u", "u"};
        CHECK(sm::traffic_bytes_per_cell(p, mreg) == 4 + 4 + 12);
    }
    SUBCASE("an exchange record has no traffic") {
        p.role = sm::PassRole::exchange;
        p.reads = {"f", "rho"};
        p.writes = {"f", "rho"};
        p.exchange = {{"f", "", md::HaloMode::ddf}, {"rho", "", md::HaloMode::read}};
        CHECK(sm::traffic_bytes_per_cell(p, mreg) == 0);
    }
    SUBCASE("a record without reads and writes") {
        CHECK(sm::traffic_bytes_per_cell(p, mreg) == 0);
    }
    SUBCASE("16-bit storage halves the populations") {
        md::ModelConfig c16 = cfg;
        c16.storage["f"] = md::Elem::f16s;
        c16.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "output.fields"};
        const md::ModelRegistry m16 = md::build_registry(md::resolve(reg, c16.modules), c16);
        p.reads = {"f", "celltype:kind"};
        p.writes = {"f"};
        CHECK(sm::traffic_bytes_per_cell(p, m16) == 77);
    }
}

TEST_CASE("describe of an MRT program: the same sections, no bulk viscosity line yet") {
    const md::ModuleRegistry reg = load_modules();
    const md::ModelConfig cfg = mrt_config(1.7);
    sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg));
    sm::bind_kernels(s, md::assemble(reg, cfg));
    const md::ModelRegistry mreg = md::build_registry(md::resolve(reg, cfg.modules), cfg);
    const std::string text = sm::describe(s, mreg, cfg);
    CHECK(contains(text, "\nmodel: lattice.d3q19, streaming.inplace, boundary.wall, collision.mrt.d3q19, output.fields; wall mode one_step; f16s accessor "));
    CHECK(contains(text, "\n" + fields_line(mreg, mreg.celltypes) + "\n"));
    CHECK(contains(text, "\nwriting pinned by: none\n"));
    CHECK(contains(text, "\nexchange transport: none (one block)\n"));
    CHECK(text.find("bulk") == std::string::npos);
    CHECK(sm::describe(s, mreg, cfg) == text);
}
