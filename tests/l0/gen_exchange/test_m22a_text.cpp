#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <regex>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "model/registry/registry.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

ModelConfig config(const char* lattice, WallMode wall, Elem storage, std::array<std::uint32_t, 3> owned, std::array<bool, 3> split) {
    ModelConfig c;
    c.modules = {std::string("lattice.") + lattice, "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    c.storage["f"] = storage;
    c.wall = wall;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{owned, split, 1};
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

std::string kernel_text(const std::string& text, const std::string& name) {
    const std::string head = "KERNEL void " + name + "(";
    const std::size_t a = text.find(head);
    if (a == std::string::npos) return "";
    std::size_t b = text.size();
    for (const char* mark : {"KERNEL void ", "/* ===="}) {
        const std::size_t p = text.find(mark, a + head.size());
        if (p != std::string::npos) b = std::min(b, p);
    }
    return text.substr(a, b - a);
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

bool is_exchange_name(const std::string& n) { return n.rfind("xpack_", 0) == 0 || n.rfind("xunpack_", 0) == 0 || n == "xgpack" || n == "xgunpack"; }

struct Want {
    const char* name;
    turbolbm::ArgType type;
    ArgSource::Kind kind;
    const char* source;
};

void check_args(const KernelInfo& k, const std::vector<Want>& want) {
    INFO("kernel " << k.name);
    REQUIRE(k.args.size() == want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        CHECK(k.args[i].name == want[i].name);
        CHECK(k.args[i].type == want[i].type);
        if (want[i].source != nullptr) {
            CHECK(k.args[i].src.kind == want[i].kind);
            CHECK(k.args[i].src.name == want[i].source);
        }
    }
}

std::vector<int> literals(const std::string& body, const std::regex& re) {
    std::vector<int> v;
    for (std::sregex_iterator it(body.begin(), body.end(), re), end; it != end; ++it) v.push_back(std::stoi((*it)[1].str()));
    std::sort(v.begin(), v.end());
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

struct Off2 {
    int code, ox, oy;
};
const std::array<Off2, 8> kOffsets = {{{9, -1, -1}, {10, 0, -1}, {11, 1, -1}, {12, -1, 0}, {14, 1, 0}, {15, -1, 1}, {16, 0, 1}, {17, 1, 1}}};

bool in_shape(HaloShape s, const Off2& o) { return s == HaloShape::faces ? (o.ox == 0 || o.oy == 0) : true; }

struct Expect {
    std::vector<int> codes, entries;
};

Expect field_expect(HaloShape shape, int comps, std::array<int, 3> N) {
    Expect e;
    for (const Off2& o : kOffsets) {
        if (!in_shape(shape, o)) continue;
        e.codes.push_back(o.code);
        e.entries.push_back(comps * (o.ox != 0 ? 1 : N[0]) * (o.oy != 0 ? 1 : N[1]) * N[2]);
    }
    std::sort(e.codes.begin(), e.codes.end());
    std::sort(e.entries.begin(), e.entries.end());
    return e;
}

}

TEST_CASE("single block text unchanged: no exchange kernel, kernel list as without a split") {
    const ModuleRegistry reg = load();
    for (const char* lattice : {"d2q9", "d3q19"})
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            INFO("lattice " << lattice << ", wall mode " << (wall == WallMode::one_step ? "one_step" : "implicit"));
            const std::array<std::uint32_t, 3> owned = std::string(lattice) == "d2q9" ? std::array<std::uint32_t, 3>{8, 6, 1} : std::array<std::uint32_t, 3>{8, 6, 4};
            const ProgramSource ps = assemble(reg, config(lattice, wall, Elem::f32, owned, {false, false, false}));
            CHECK(ps.text.find("xpack_") == std::string::npos);
            CHECK(ps.text.find("xunpack_") == std::string::npos);
            for (const KernelInfo& k : ps.kernels) CHECK_MESSAGE(!is_exchange_name(k.name), k.name);
            std::array<bool, 3> split = {true, true, false};
            const ProgramSource sp = assemble(reg, config(lattice, wall, Elem::f32, owned, split));
            std::vector<std::string> base, with;
            for (const KernelInfo& k : ps.kernels) base.push_back(k.name);
            for (const KernelInfo& k : sp.kernels) with.push_back(k.name);
            REQUIRE(with.size() > base.size());
            CHECK(std::equal(base.begin(), base.end(), with.begin()));
            for (std::size_t i = 0; i < base.size(); ++i) CHECK(!is_exchange_name(with[i]));
            for (std::size_t i = base.size(); i < with.size(); ++i) CHECK_MESSAGE(is_exchange_name(with[i]), with[i]);
        }
}

TEST_CASE("split block: one xpack and one xunpack per set and per read-halo field, in registry order") {
    const ModuleRegistry reg = load();
    for (const char* lattice : {"d2q9", "d3q19"}) {
        const std::array<std::uint32_t, 3> owned = std::string(lattice) == "d2q9" ? std::array<std::uint32_t, 3>{7, 5, 1} : std::array<std::uint32_t, 3>{6, 5, 4};
        const ModelConfig cfg = config(lattice, WallMode::one_step, Elem::f32, owned, {true, true, false});
        const ProgramSource ps = assemble(reg, cfg);
        const ModelRegistry mr = build_registry(resolve(reg, cfg), cfg);
        std::vector<std::string> want = {"xpack_f", "xunpack_f"};
        std::vector<std::string> read_fields;
        for (const FieldSpec& f : mr.fields.fields())
            if (f.halo == HaloMode::read) {
                want.push_back("xpack_" + f.name);
                want.push_back("xunpack_" + f.name);
                read_fields.push_back(f.name);
            }
        want.push_back("xgpack");
        want.push_back("xgunpack");
        INFO("lattice " << lattice);
        CHECK(read_fields == std::vector<std::string>{"celltype", "rho", "u"});
        std::vector<std::string> got;
        for (const KernelInfo& k : ps.kernels)
            if (is_exchange_name(k.name)) got.push_back(k.name);
        CHECK(got == want);
        for (const std::string& n : want) {
            CHECK_MESSAGE(count_of(ps.text, "KERNEL void " + n + "(") == 1, n);
            const KernelInfo* k = find_kernel(ps, n);
            REQUIRE(k != nullptr);
            CHECK(k->role == KernelRole::view);
            CHECK(k->instance == "exchange");
            CHECK(k->shape == LaunchShape::linear);
            CHECK((k->domain == std::array<std::uint32_t, 3>{0, 0, 0}));
        }
        CHECK(ps.text.find("xpack_fld") == std::string::npos);
    }
}

TEST_CASE("split block: kernel heads and arguments of the exchange kernels") {
    const ModuleRegistry reg = load();
    const ProgramSource ps = assemble(reg, config("d3q19", WallMode::one_step, Elem::f32, {6, 5, 4}, {true, true, false}));
    const std::string text = squeeze(ps.text);
    CHECK(text.find("KERNEL void xpack_f(GLOBAL uchar* restrict msg, const ulong msg_off, const uint code, const GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f)") != std::string::npos);
    CHECK(text.find("KERNEL void xunpack_f(const GLOBAL uchar* restrict msg, const ulong msg_off, const uint code, GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f)") != std::string::npos);
    CHECK(text.find("KERNEL void xpack_rho(GLOBAL uchar* restrict msg, const ulong msg_off, const uint code, const GLOBAL fld_rho_t* restrict fld_rho)") != std::string::npos);
    CHECK(text.find("KERNEL void xunpack_rho(const GLOBAL uchar* restrict msg, const ulong msg_off, const uint code, GLOBAL fld_rho_t* restrict fld_rho)") != std::string::npos);
    CHECK(text.find("KERNEL void xpack_u(GLOBAL uchar* restrict msg, const ulong msg_off, const uint code, const GLOBAL fld_u_t* restrict fld_u)") != std::string::npos);
    CHECK(text.find("KERNEL void xunpack_u(const GLOBAL uchar* restrict msg, const ulong msg_off, const uint code, GLOBAL fld_u_t* restrict fld_u)") != std::string::npos);
    CHECK(text.find("KERNEL void xpack_celltype(GLOBAL uchar* restrict msg, const ulong msg_off, const uint code, const GLOBAL fld_celltype_t* restrict fld_celltype)") != std::string::npos);
    CHECK(text.find("KERNEL void xunpack_celltype(const GLOBAL uchar* restrict msg, const ulong msg_off, const uint code, GLOBAL fld_celltype_t* restrict fld_celltype)") != std::string::npos);

    const std::vector<Want> pack_f = {{"msg", turbolbm::ArgType::buffer, ArgSource::Kind::output, "msg"},
                                      {"msg_off", turbolbm::ArgType::u64, ArgSource::Kind::output, nullptr},
                                      {"code", turbolbm::ArgType::u32, ArgSource::Kind::output, nullptr},
                                      {"pop_f", turbolbm::ArgType::buffer_const, ArgSource::Kind::population, "f"},
                                      {"fld_celltype", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "celltype"},
                                      {"parity_f", turbolbm::ArgType::u32, ArgSource::Kind::parity, "f"}};
    std::vector<Want> unpack_f = pack_f;
    unpack_f[0].type = turbolbm::ArgType::buffer_const;
    unpack_f[3].type = turbolbm::ArgType::buffer;
    REQUIRE(find_kernel(ps, "xpack_f") != nullptr);
    REQUIRE(find_kernel(ps, "xunpack_f") != nullptr);
    check_args(*find_kernel(ps, "xpack_f"), pack_f);
    check_args(*find_kernel(ps, "xunpack_f"), unpack_f);
    for (const char* field : {"rho", "u", "celltype"}) {
        const std::string fld = std::string("fld_") + field;
        std::vector<Want> pw = {{"msg", turbolbm::ArgType::buffer, ArgSource::Kind::output, "msg"},
                                {"msg_off", turbolbm::ArgType::u64, ArgSource::Kind::output, nullptr},
                                {"code", turbolbm::ArgType::u32, ArgSource::Kind::output, nullptr},
                                {fld.c_str(), turbolbm::ArgType::buffer_const, ArgSource::Kind::field, field}};
        std::vector<Want> uw = pw;
        uw[0].type = turbolbm::ArgType::buffer_const;
        uw[3].type = turbolbm::ArgType::buffer;
        REQUIRE(find_kernel(ps, std::string("xpack_") + field) != nullptr);
        REQUIRE(find_kernel(ps, std::string("xunpack_") + field) != nullptr);
        check_args(*find_kernel(ps, std::string("xpack_") + field), pw);
        check_args(*find_kernel(ps, std::string("xunpack_") + field), uw);
    }
}

TEST_CASE("split block: one case per offset with entries, literal entry counts, no run-time divisor") {
    const ModuleRegistry reg = load();
    struct Row {
        const char* lattice;
        std::array<std::uint32_t, 3> owned;
        int dim;
        std::vector<int> f_entries;
    };
    const Row rows[2] = {{"d3q19", {6, 5, 4}, 3, {4, 4, 4, 4, 100, 100, 120, 120}}, {"d2q9", {7, 5, 1}, 2, {1, 1, 1, 1, 15, 15, 21, 21}}};
    const std::regex case_re(R"(case\s+([0-9]+)\s*:)");
    const std::regex entries_re(R"(if\s*\(\s*e\s*>=\s*([0-9]+)[uUlL]*\s*\)\s*return\s*;)");
    for (const Row& row : rows)
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            INFO("lattice " << row.lattice << ", wall mode " << (wall == WallMode::one_step ? "one_step" : "implicit"));
            const ModelConfig cfg = config(row.lattice, wall, Elem::f32, row.owned, {true, true, false});
            const ProgramSource ps = assemble(reg, cfg);
            const ModelRegistry mr = build_registry(resolve(reg, cfg), cfg);
            const std::array<int, 3> N = {static_cast<int>(row.owned[0]), static_cast<int>(row.owned[1]), static_cast<int>(row.owned[2])};

            const std::vector<int> all_codes = {9, 10, 11, 12, 14, 15, 16, 17};
            for (const char* kernel : {"xpack_f", "xunpack_f"}) {
                INFO("kernel " << kernel);
                const std::string body = strip_comments(kernel_text(ps.text, kernel));
                REQUIRE(!body.empty());
                CHECK(body.find("switch (code)") != std::string::npos);
                CHECK(literals(body, case_re) == all_codes);
                CHECK(literals(body, entries_re) == row.f_entries);
                CHECK(body.find("return;") != std::string::npos);
                check_literal_divisors(body, kernel);
                CHECK(body.find("parity_f", body.find('{')) != std::string::npos);
            }
            for (const char* name : {"rho", "u", "celltype"}) {
                const FieldSpec* f = mr.fields.find(name);
                REQUIRE(f != nullptr);
                const Expect e = field_expect(f->halo_shape, static_cast<int>(f->components), N);
                for (const char* prefix : {"xpack_", "xunpack_"}) {
                    const std::string kernel = std::string(prefix) + name;
                    INFO("kernel " << kernel);
                    const std::string body = strip_comments(kernel_text(ps.text, kernel));
                    REQUIRE(!body.empty());
                    CHECK(body.find("switch (code)") != std::string::npos);
                    CHECK(literals(body, case_re) == e.codes);
                    CHECK(literals(body, entries_re) == e.entries);
                    check_literal_divisors(body, kernel);
                }
            }
            const FieldSpec* rho = mr.fields.find("rho");
            const FieldSpec* u = mr.fields.find("u");
            REQUIRE(rho != nullptr);
            REQUIRE(u != nullptr);
            CHECK(rho->components == 1);
            CHECK(static_cast<int>(u->components) == row.dim);
        }
}
