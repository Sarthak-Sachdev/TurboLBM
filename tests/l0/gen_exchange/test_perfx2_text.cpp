#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/gen_exchange/exchange_plan.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/blocks.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

ModelConfig base_config(const char* lattice, WallMode wall, std::array<std::uint32_t, 3> owned, std::array<bool, 3> split) {
    ModelConfig c;
    c.modules = {std::string("lattice.") + lattice, "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    c.storage["f"] = Elem::f32;
    c.wall = wall;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{owned, split, 1};
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = ParamValue{{1.7}, false};
    c.f16s = F16sVariant::software;
    return c;
}

struct PModel {
    std::string key;
    ModelConfig cfg;
};

std::vector<PModel> models(std::array<bool, 3> split = {true, true, false}) {
    const std::array<std::uint32_t, 3> o2 = {7, 5, 1}, o3 = {6, 5, 4};
    std::vector<PModel> v;
    v.push_back({"d2q9_one_step", base_config("d2q9", WallMode::one_step, o2, split)});
    v.push_back({"d2q9_implicit", base_config("d2q9", WallMode::implicit, o2, split)});
    v.push_back({"d3q19_one_step", base_config("d3q19", WallMode::one_step, o3, split)});
    v.push_back({"d3q19_implicit", base_config("d3q19", WallMode::implicit, o3, split)});
    ModelConfig th = base_config("d3q19", WallMode::one_step, o3, split);
    th.modules.insert(th.modules.end() - 1, "thermal.d3q7");
    th.storage["g"] = Elem::f32;
    th.derived_outputs = {"rho", "u", "T"};
    th.params["tau_T"] = ParamValue{{0.8}, false};
    th.params["beta"] = ParamValue{{0.01}, false};
    th.params["gravity"] = ParamValue{{0.0, 0.0, -1.0}, false};
    th.params["T0"] = ParamValue{{1.0}, false};
    th.params["T_ref"] = ParamValue{{1.0}, false};
    v.push_back({"thermal_d3q19", th});
    ModelConfig fs = base_config("d3q19", WallMode::one_step, o3, split);
    fs.modules.push_back("free_surface");
    v.push_back({"free_surface_d3q19", fs});
    ModelConfig tr = base_config("d3q19", WallMode::one_step, o3, split);
    tr.modules.push_back("observe.sums");
    tr.modules.push_back("particles");
    tr.modules.push_back("particles.two_way");
    tr.params["capacity"] = ParamValue{{5000.0}, false};
    tr.params["kernel"] = ParamValue{{0.0}, false};
    tr.params["integrator"] = ParamValue{{0.0}, false};
    v.push_back({"tracers_d3q19", tr});
    return v;
}

ModuleRegistry load() {
    ModuleRegistry r;
    r.load_tree(turbolbm_m08::modules_root());
    return r;
}

std::string squeeze(const std::string& s) {
    std::string r;
    bool space = false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            space = true;
            continue;
        }
        if (space && !r.empty()) r += ' ';
        space = false;
        r += c;
    }
    return r;
}

std::string strip_comments(const std::string& s) {
    std::string r;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s.compare(i, 2, "/*") == 0) {
            const std::size_t e = s.find("*/", i + 2);
            i = e == std::string::npos ? s.size() : e + 1;
        } else if (s.compare(i, 2, "//") == 0) {
            const std::size_t e = s.find('\n', i);
            i = e == std::string::npos ? s.size() : e;
        } else {
            r += s[i];
        }
    }
    return r;
}

std::size_t match_brace(const std::string& s, std::size_t open) {
    int depth = 0;
    for (std::size_t i = open; i < s.size(); ++i) {
        if (s[i] == '{') ++depth;
        if (s[i] == '}' && --depth == 0) return i;
    }
    return std::string::npos;
}

std::string kernel_exact(const std::string& text, const std::string& name) {
    const std::string head = "KERNEL void " + name + "(";
    const std::size_t a = text.find(head);
    if (a == std::string::npos) return "";
    const std::size_t open = text.find('{', a);
    if (open == std::string::npos) return "";
    const std::size_t close = match_brace(text, open);
    return close == std::string::npos ? "" : text.substr(a, close + 1 - a);
}

using turbolbm::test::count_of;
using turbolbm::test::find_kernel;

bool has_prefix(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

std::vector<std::string> kinds_of_program(const ProgramSource& ps) {
    std::vector<std::string> v;
    for (const KernelInfo& k : ps.kernels)
        if (has_prefix(k.name, "xpack_")) v.push_back(k.name.substr(6));
    return v;
}

void check_literal_divisors(const std::string& body, const std::string& what) {
    const std::string s = strip_comments(body);
    const std::regex ok(R"([/%]\s*(\(\s*[A-Za-z_ ]+\)\s*)?\(*\s*[0-9])");
    std::size_t operators = 0;
    for (char c : s) operators += (c == '/' || c == '%') ? 1u : 0u;
    std::size_t literal = 0;
    for (std::sregex_iterator it(s.begin(), s.end(), ok), end; it != end; ++it) ++literal;
    CHECK_MESSAGE(literal == operators, what << ": a division or remainder by a value that is not a literal");
}

std::map<int, std::string> cases_at(const std::string& s, std::size_t open) {
    std::map<int, std::string> out;
    const std::size_t close = match_brace(s, open);
    REQUIRE(close != std::string::npos);
    std::size_t i = open + 1;
    while (i < close) {
        const bool word_start = i == 0 || !(std::isalnum(static_cast<unsigned char>(s[i - 1])) || s[i - 1] == '_');
        if (word_start && s.compare(i, 4, "case") == 0) {
            std::size_t j = i + 4;
            while (j < close && std::isspace(static_cast<unsigned char>(s[j]))) ++j;
            std::size_t digits = j;
            while (digits < close && std::isdigit(static_cast<unsigned char>(s[digits]))) ++digits;
            REQUIRE(digits > j);
            const int n = std::stoi(s.substr(j, digits - j));
            j = digits;
            while (j < close && (std::isspace(static_cast<unsigned char>(s[j])) || s[j] == ':')) ++j;
            REQUIRE(s[j] == '{');
            const std::size_t end = match_brace(s, j);
            REQUIRE(end != std::string::npos);
            out[n] = s.substr(j + 1, end - j - 1);
            i = end + 1;
            continue;
        }
        if (s[i] == '{') {
            i = match_brace(s, i) + 1;
            continue;
        }
        ++i;
    }
    return out;
}

std::map<int, std::string> code_cases(const std::string& stripped) {
    const std::size_t sw = stripped.find("switch (code)");
    REQUIRE(sw != std::string::npos);
    const std::size_t open = stripped.find('{', sw);
    REQUIRE(open != std::string::npos);
    return cases_at(stripped, open);
}

struct CaseText {
    std::string body, pre;
};
CaseText split_case(const std::string& inner) {
    CaseText c;
    const std::size_t a = inner.find("if (e >=");
    const std::size_t b = inner.rfind("break;");
    REQUIRE(a != std::string::npos);
    REQUIRE(b != std::string::npos);
    REQUIRE(b > a);
    c.body = squeeze(inner.substr(a, b + 6 - a));
    c.pre = squeeze(inner.substr(0, a));
    return c;
}

std::string with_read_first(std::string s) {
    const std::string store = ") pdst[", tail = "] = v;";
    for (std::size_t p = s.rfind(store); p != std::string::npos; p = p == 0 ? std::string::npos : s.rfind(store, p - 1)) {
        const std::size_t end = s.find(tail, p);
        REQUIRE(end != std::string::npos);
        int depth = 0;
        std::size_t open = p;
        for (;; --open) {
            if (s[open] == ')') ++depth;
            if (s[open] == '(' && --depth == 0) break;
            REQUIRE(open > 0);
        }
        REQUIRE(open >= 3);
        REQUIRE(s.compare(open - 3, 3, "if ") == 0);
        const std::string cond = s.substr(open + 1, p - open - 1), at = s.substr(p + store.size(), end - p - store.size());
        s.replace(open - 3, end + tail.size() - (open - 3), "if (" + cond + ") { const ulong at = " + at + "; if (pdst[at] != v) pdst[at] = v; }");
        p = open - 3;
    }
    const std::string field = "pdst[at] = msg_in[e];", guard = "if (pdst[at] != msg_in[e]) ";
    for (std::size_t p = s.find(field); p != std::string::npos; p = s.find(field, p + guard.size() + field.size())) s.replace(p, field.size(), guard + field);
    return s;
}

std::vector<int> codes_of_block(const BlockGeometry& g) {
    std::vector<int> v;
    for (const Offset& o : block_offsets(g)) v.push_back(exchange_offset_code(o));
    return v;
}

template <class R, class C>
std::vector<std::string> kinds_via_adl(const R& r, const C& c) {
    if constexpr (requires { { exchange_kinds(r, c) } -> std::convertible_to<std::vector<std::string>>; }) {
        return exchange_kinds(r, c);
    } else {
        FAIL("turbolbm::model::exchange_kinds(const ModelRegistry&, const ModelConfig&) -> std::vector<std::string> is missing (design note)");
        return {};
    }
}

std::string golden_path() { return std::string(TURBOLBM_SOURCE_DIR) + "/tests/l0/gen_exchange/data/perf_x2_golden.txt"; }

std::string hex(std::uint64_t v) {
    std::ostringstream s;
    s << "0x" << std::hex << std::setw(16) << std::setfill('0') << v;
    return s.str();
}

std::vector<std::string> golden_lines(const ModuleRegistry& reg) {
    std::vector<std::string> out;
    for (const PModel& m : models()) {
        const ProgramSource ps = assemble(reg, m.cfg);
        for (const KernelInfo& k : ps.kernels)
            if (has_prefix(k.name, "xpack_") || has_prefix(k.name, "xunpack_")) {
                const std::string t = kernel_exact(ps.text, k.name);
                REQUIRE_MESSAGE(!t.empty(), m.key << " " << k.name);
                out.push_back(m.key + " " + k.name + " " + hex(turbolbm_m17b::fnv1a64(t)));
            }
    }
    return out;
}

}

TEST_CASE("X1 golden generator: writes tests/l0/gen_exchange/data/perf_x2_golden.txt from the program text of the head it runs on" * doctest::skip()) {
    const ModuleRegistry reg = load();
    for (const PModel& m : models()) {
        const ProgramSource ps = assemble(reg, m.cfg);
        REQUIRE_MESSAGE(ps.text.find("xgpack") == std::string::npos, "this head already has the merged kernels: the golden file must come from d55c1a9, not from a changed emitter");
    }
    const std::vector<std::string> lines = golden_lines(reg);
    REQUIRE(!lines.empty());
    std::ofstream out(golden_path(), std::ios::binary | std::ios::trunc);
    REQUIRE_MESSAGE(out.good(), "cannot write " << golden_path() << " (create the folder tests/l0/gen_exchange/data first)");
    std::cout << "BEGIN perf_x2_golden.txt\n";
    for (const std::string& l : lines) {
        out << l << "\n";
        std::cout << l << "\n";
    }
    std::cout << "END perf_x2_golden.txt (" << lines.size() << " lines)\n";
}

TEST_CASE("X1 (a) golden: the texts of xpack_<n> and xunpack_<n> of every model are those of d55c1a9") {
    std::ifstream in(golden_path(), std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "missing " << golden_path() << ": the implementer produces it from d55c1a9 before changing the emitter (comment at the top of test_perfx2_text.cpp)");
    std::map<std::string, std::string> want;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        std::istringstream ls(line);
        std::string key, kernel, h;
        REQUIRE_MESSAGE((ls >> key >> kernel >> h), "malformed golden line: " << line);
        want[key + " " + kernel] = h;
    }
    REQUIRE_MESSAGE(!want.empty(), "the golden file is empty");
    const ModuleRegistry reg = load();
    std::size_t checked = 0;
    for (const PModel& m : models()) {
        const ProgramSource ps = assemble(reg, m.cfg);
        std::size_t kernels = 0;
        for (const KernelInfo& k : ps.kernels) {
            if (!has_prefix(k.name, "xpack_") && !has_prefix(k.name, "xunpack_")) continue;
            ++kernels;
            const auto it = want.find(m.key + " " + k.name);
            REQUIRE_MESSAGE(it != want.end(), "the golden file has no line for " << m.key << " " << k.name);
            const std::string t = kernel_exact(ps.text, k.name);
            CHECK_MESSAGE(hex(turbolbm_m17b::fnv1a64(t)) == it->second, m.key << " " << k.name << ": the text of a per-offset kernel changed");
            ++checked;
        }
        CHECK_MESSAGE(kernels >= 4, m.key << ": expected at least a pair per set and per read-halo field");
    }
    CHECK(checked == want.size());
}

TEST_CASE("X1 (b) (e): the merged kernels follow the per-offset ones, same role, instance, shape and domain; each case body equals the per-offset case body; the pointer line reads the right message") {
    const ModuleRegistry reg = load();
    for (const PModel& m : models()) {
        INFO("model " << m.key);
        const ProgramSource ps = assemble(reg, m.cfg);
        const std::vector<std::string> kinds = kinds_of_program(ps);
        REQUIRE(kinds.size() >= 4);
        CHECK(count_of(ps.text, "KERNEL void xgpack(") == 1);
        CHECK(count_of(ps.text, "KERNEL void xgunpack(") == 1);
        REQUIRE(ps.kernels.size() >= 2);
        CHECK(ps.kernels[ps.kernels.size() - 2].name == "xgpack");
        CHECK(ps.kernels[ps.kernels.size() - 1].name == "xgunpack");
        const KernelInfo* ref = find_kernel(ps, "xpack_" + kinds[0]);
        REQUIRE(ref != nullptr);
        for (const char* name : {"xgpack", "xgunpack"}) {
            const KernelInfo* k = find_kernel(ps, name);
            REQUIRE(k != nullptr);
            CHECK(k->role == ref->role);
            CHECK(k->role == KernelRole::view);
            CHECK(k->instance == "exchange");
            CHECK(k->shape == LaunchShape::linear);
            CHECK((k->domain == std::array<std::uint32_t, 3>{0, 0, 0}));
        }
        const std::vector<int> codes_vec = codes_of_block(m.cfg.block);
        const std::set<int> codes_all(codes_vec.begin(), codes_vec.end());
        for (const bool pack : {true, false}) {
            const std::string merged_name = pack ? "xgpack" : "xgunpack";
            const std::string merged = strip_comments(kernel_exact(ps.text, merged_name));
            REQUIRE(!merged.empty());
            const std::size_t head_end = merged.find(')');
            REQUIRE(head_end != std::string::npos);
            const std::size_t body_open = merged.find('{', head_end);
            const std::size_t kind_switch = merged.find("switch", body_open);
            REQUIRE(kind_switch != std::string::npos);
            const std::size_t kind_open = merged.find('{', kind_switch);
            const std::map<int, std::string> kind_blocks = cases_at(merged, kind_open);
            REQUIRE(kind_blocks.size() == kinds.size());
            for (std::size_t ki = 0; ki < kinds.size(); ++ki) {
                const std::string per_name = std::string(pack ? "xpack_" : "xunpack_") + kinds[ki];
                INFO("kernel " << merged_name << " kind " << ki << " = " << kinds[ki]);
                REQUIRE(kind_blocks.count(static_cast<int>(ki)) == 1);
                const std::map<int, std::string> per = code_cases(strip_comments(kernel_exact(ps.text, per_name)));
                const std::map<int, std::string> mer = code_cases(kind_blocks.at(static_cast<int>(ki)));
                std::set<int> per_codes, mer_codes;
                for (const auto& p : per) per_codes.insert(p.first);
                for (const auto& p : mer) mer_codes.insert(p.first);
                CHECK(per_codes == mer_codes);
                for (const auto& p : per) {
                    if (mer.count(p.first) == 0) continue;
                    INFO("code " << p.first);
                    const CaseText a = split_case(p.second), b = split_case(mer.at(p.first));
                    CHECK(b.body == (pack ? a.body : with_read_first(a.body)));
                    const std::string c = std::to_string(p.first);
                    if (pack) CHECK_MESSAGE(b.pre.find("msg + msg_off") != std::string::npos, "pack pointer line: " << b.pre);
                    else CHECK_MESSAGE(b.pre.find("msg_" + c + " + msg_off") != std::string::npos, "unpack pointer line must read the buffer msg_" << c << ": " << b.pre);
                }
                for (int code : per_codes) CHECK(codes_all.count(code) == 1);
            }
            check_literal_divisors(kernel_exact(ps.text, merged_name), merged_name);
        }
    }
}

TEST_CASE("X1 (c): arguments of xgpack and xgunpack: the head of design note 2.1, msg_<c> exactly for the codes of block_offsets, buffers once, parities last") {
    const ModuleRegistry reg = load();
    for (const PModel& m : models()) {
        INFO("model " << m.key);
        const ProgramSource ps = assemble(reg, m.cfg);
        const std::vector<std::string> kinds = kinds_of_program(ps);
        const std::vector<int> codes = codes_of_block(m.cfg.block);
        REQUIRE(!codes.empty());
        for (const bool pack : {true, false}) {
            const KernelInfo* g = find_kernel(ps, pack ? "xgpack" : "xgunpack");
            REQUIRE(g != nullptr);
            struct Want {
                std::string name;
                turbolbm::ArgType type;
                bool check_elem = false, check_src = false, output = false;
                Elem elem = Elem::f32;
                ArgSource src{};
            };
            std::vector<Want> want;
            if (pack) want.push_back({"msg", turbolbm::ArgType::buffer, false, false, true});
            want.push_back({"xtab", turbolbm::ArgType::buffer_const, false, false, true});
            want.push_back({"row_lo", turbolbm::ArgType::u32, false, false, true});
            want.push_back({"row_hi", turbolbm::ArgType::u32, false, false, true});
            if (!pack)
                for (int c : codes) want.push_back({"msg_" + std::to_string(c), turbolbm::ArgType::buffer_const, false, false, true});
            std::set<std::string> seen;
            std::vector<Want> parities;
            for (const std::string& kind : kinds) {
                const KernelInfo* per = find_kernel(ps, std::string(pack ? "xpack_" : "xunpack_") + kind);
                REQUIRE(per != nullptr);
                REQUIRE(per->args.size() >= 4);
                for (std::size_t i = 3; i < per->args.size(); ++i) {
                    const KernelArg& a = per->args[i];
                    if (has_prefix(a.name, "parity_")) {
                        if (seen.insert(a.name).second) parities.push_back({a.name, a.type, true, true, false, a.elem, a.src});
                    } else if (seen.insert(a.name).second) {
                        want.push_back({a.name, pack ? turbolbm::ArgType::buffer_const : turbolbm::ArgType::buffer, true, true, false, a.elem, a.src});
                    }
                }
            }
            for (const Want& w : parities) want.push_back(w);
            REQUIRE_MESSAGE(g->args.size() == want.size(), (pack ? "xgpack" : "xgunpack") << ": " << g->args.size() << " arguments, expected " << want.size());
            for (std::size_t i = 0; i < want.size(); ++i) {
                INFO("argument " << i << " of " << g->name);
                CHECK(g->args[i].name == want[i].name);
                CHECK(g->args[i].type == want[i].type);
                if (want[i].output) CHECK(g->args[i].src.kind == ArgSource::Kind::output);
                if (want[i].check_elem) CHECK(g->args[i].elem == want[i].elem);
                if (want[i].check_src) {
                    CHECK(g->args[i].src.kind == want[i].src.kind);
                    CHECK(g->args[i].src.name == want[i].src.name);
                }
            }
            std::size_t msg_args = 0;
            for (const KernelArg& a : g->args) msg_args += has_prefix(a.name, "msg_") ? 1u : 0u;
            CHECK(msg_args == (pack ? 0u : codes.size()));
        }
    }
}

TEST_CASE("X1 (c) text: the heads of xgpack and xgunpack of D3Q19 split in x and y, exactly") {
    const ModuleRegistry reg = load();
    const ProgramSource ps = assemble(reg, base_config("d3q19", WallMode::one_step, {6, 5, 4}, {true, true, false}));
    const std::string text = squeeze(ps.text);
    const std::string pack_head = "KERNEL void xgpack(GLOBAL uchar* restrict msg, const GLOBAL ulong* restrict xtab, const uint row_lo, const uint row_hi, const GLOBAL pop_f_t* restrict pop_f, "
                                  "const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL fld_rho_t* restrict fld_rho, const GLOBAL fld_u_t* restrict fld_u, const uint parity_f)";
    std::string unpack_head = "KERNEL void xgunpack(const GLOBAL ulong* restrict xtab, const uint row_lo, const uint row_hi";
    for (int c : {9, 10, 11, 12, 14, 15, 16, 17}) unpack_head += ", const GLOBAL uchar* msg_" + std::to_string(c);
    unpack_head += ", GLOBAL pop_f_t* restrict pop_f, GLOBAL fld_celltype_t* fld_celltype, GLOBAL fld_rho_t* restrict fld_rho, GLOBAL fld_u_t* restrict fld_u, const uint parity_f)";
    CHECK(text.find(pack_head) != std::string::npos);
    CHECK(text.find(unpack_head) != std::string::npos);
    CHECK(text.find("KERNEL void xpack_f(GLOBAL uchar* restrict msg, const ulong msg_off, const uint code, const GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f)") !=
          std::string::npos);
}

TEST_CASE("X1: a block without a split axis has no merged kernel, and the kernel list of a split block is the unsplit list followed by exchange kernels only") {
    const ModuleRegistry reg = load();
    const std::vector<PModel> split = models();
    const std::vector<PModel> unsplit = models({false, false, false});
    REQUIRE(split.size() == unsplit.size());
    for (std::size_t i = 0; i < split.size(); ++i) {
        INFO("model " << split[i].key);
        const ProgramSource a = assemble(reg, unsplit[i].cfg);
        CHECK(a.text.find("xgpack") == std::string::npos);
        CHECK(a.text.find("xgunpack") == std::string::npos);
        CHECK(a.text.find("xpack_") == std::string::npos);
        for (const KernelInfo& k : a.kernels) CHECK_MESSAGE((k.name != "xgpack" && k.name != "xgunpack"), k.name);
        CHECK(kinds_via_adl(build_registry(resolve(reg, unsplit[i].cfg), unsplit[i].cfg), unsplit[i].cfg).empty());
    }
}

TEST_CASE("X2: exchange_kinds equals the order of the xpack_ kernels of the program, for plain, thermal, free-surface and tracer models") {
    const ModuleRegistry reg = load();
    for (const PModel& m : models()) {
        INFO("model " << m.key);
        const ProgramSource ps = assemble(reg, m.cfg);
        const ModelRegistry mr = build_registry(resolve(reg, m.cfg), m.cfg);
        const std::vector<std::string> got = kinds_via_adl(mr, m.cfg);
        const std::vector<std::string> want = kinds_of_program(ps);
        REQUIRE(!want.empty());
        CHECK(got == want);
        std::vector<std::string> unpack_order;
        for (const KernelInfo& k : ps.kernels)
            if (has_prefix(k.name, "xunpack_")) unpack_order.push_back(k.name.substr(8));
        CHECK(unpack_order == want);
    }
    const ProgramSource ps = assemble(reg, models()[2].cfg);
    CHECK(find_kernel(ps, "xgpack") != nullptr);
    CHECK(find_kernel(ps, "xgunpack") != nullptr);
}

TEST_CASE("the default exchange path of a block group is the merged one") {
    const turbolbm::sim::BlockGroupConfig c{};
    CHECK((c.exchange_path == turbolbm::sim::ExchangePath::merged));
}
