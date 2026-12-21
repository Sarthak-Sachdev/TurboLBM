#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "m17b_support.hpp"
#include "model/assembler/internal.hpp"

using namespace turbolbm_m17b;

namespace {

const char* kNbText =
    "for (int k = 1; k < Q; k++) {\n"
    "    const index_t m17b_y = nb[OPP[k]];\n"
    "    if (m17b_y == n) { }\n"
    "}\n";

std::vector<std::string> nb_function_cases(const std::string& text) {
    const std::vector<std::string> lines = split_lines(text);
    const std::size_t head = find_line(lines, "static inline index_t neighbour_at(const index_t n, const uint4 xyz, const int k)");
    std::vector<std::string> out;
    if (head >= lines.size()) return out;
    for (std::size_t i = head + 1; i < lines.size(); ++i) {
        const std::string t = trim(lines[i]);
        const std::string tag = "case " + std::to_string(out.size()) + ": return ";
        if (t.rfind(tag, 0) == 0 && t.back() == ';') out.push_back(t.substr(tag.size(), t.size() - tag.size() - 1));
        else if (t.rfind("default:", 0) == 0) break;
    }
    return out;
}

std::map<int, std::string> streaming_nb_lines(const std::string& text) {
    std::map<int, std::string> out;
    for (const std::string& raw : split_lines(text)) {
        const std::string t = trim(raw);
        const std::string head = "const index_t nb";
        if (t.rfind(head, 0) != 0 || t.size() <= head.size() || !std::isdigit(static_cast<unsigned char>(t[head.size()]))) continue;
        std::size_t p = head.size();
        int k = 0;
        while (p < t.size() && std::isdigit(static_cast<unsigned char>(t[p]))) k = 10 * k + (t[p++] - '0');
        const std::string eq = " = ";
        if (t.compare(p, eq.size(), eq) != 0 || t.back() != ';') continue;
        const std::string expr = t.substr(p + eq.size(), t.size() - p - eq.size() - 1);
        const auto it = out.find(k);
        if (it != out.end()) CHECK_MESSAGE(it->second == expr, "streaming line nb" << k << " differs between occurrences");
        out[k] = expr;
    }
    return out;
}

std::string own_text(std::string t) {
    for (const char* cut : {"__attribute__((always_inline))\nstatic inline index_t neighbour_at(","/* ==== kernel "}) {
        const std::size_t at = t.find(cut);
        if (at != std::string::npos) t.resize(at);
    }
    return t;
}

}

TEST_CASE("nb: a fragment reading nb[OPP[k]] assembles; no array is emitted, the use is a call of the one neighbour function written before the first kernel") {
    const ParsedModule pm(observe_toml("test.nbuser", "\"nb\""), {{"frag.clh", kNbText}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    for (const Lat* lat : {&kD2Q9, &kD3Q19})
        for (const char* gen : {"streaming.inplace", "streaming.two_array"})
            for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
                INFO(lat->module << " " << gen << " " << wall_name(wall));
                md::ProgramSource ps;
                REQUIRE_NOTHROW(ps = md::assemble(reg, config(*lat, gen, wall, {"test.nbuser"})));
                CHECK(count_of(ps.text, "const index_t nb[") == 0u);
                CHECK(count_of(ps.text, "static inline index_t neighbour_at(") == 1u);
                CHECK(count_of(ps.text, "neighbour_at(n, xyz, OPP[k])") == 3u);
                CHECK(ps.text.find("static inline index_t neighbour_at(") < ps.text.find("/* ==== kernel "));
                for (const char* kernel : {"fused_main_lean", "fused_main_writing", "fused_main_moments"}) {
                    INFO("kernel " << kernel);
                    const std::string text = kernel_text(ps, kernel);
                    REQUIRE_FALSE(text.empty());
                    CHECK(count_of(text, "nb[") == 0u);
                    CHECK(count_of(text, "const index_t m17b_y = neighbour_at(n, xyz, OPP[k]);") == 1u);
                }
                const std::vector<std::string> el = nb_function_cases(ps.text);
                REQUIRE(el.size() == lat->q);
                CHECK(el[0] == "n");
                CHECK(count_of(ps.text, "default: return n;") >= 1u);
                const std::map<int, std::string> stream = streaming_nb_lines(ps.text);
                CHECK_FALSE(stream.empty());
                for (const auto& [k, expr] : stream) {
                    INFO("direction " << k);
                    REQUIRE(k >= 1);
                    REQUIRE(static_cast<std::size_t>(k) < el.size());
                    CHECK(el[static_cast<std::size_t>(k)] == expr);
                }
                if (std::string(gen) == "streaming.inplace") CHECK(stream.size() == lat->q - 1u);
            }
}

TEST_CASE("nb: only a program with a placed fragment that declares nb gets the function; a kernel without the fragment keeps its text") {
    const ParsedModule pm(observe_toml("test.nbuser", "\"nb\"", "\"writing\""), {{"frag.clh", kNbText}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(wall_name(wall));
        const md::ProgramSource base = md::assemble(reg, config(kD3Q19, "streaming.inplace", wall));
        const md::ProgramSource with = md::assemble(reg, config(kD3Q19, "streaming.inplace", wall, {"test.nbuser"}));
        CHECK(count_of(base.text, "neighbour_at") == 0u);
        CHECK(count_of(with.text, "const index_t nb[") == 0u);
        CHECK(count_of(with.text, "static inline index_t neighbour_at(") == 1u);
        CHECK(has(kernel_text(with, "fused_main_writing"), "neighbour_at(n, xyz, OPP[k])"));
        CHECK_FALSE(has(own_text(kernel_text(with, "fused_main_lean")), "neighbour_at"));
        CHECK_FALSE(has(own_text(kernel_text(with, "fused_main_moments")), "neighbour_at"));
        CHECK(own_text(kernel_text(with, "fused_main_lean")) == own_text(kernel_text(base, "fused_main_lean")));
        CHECK(own_text(kernel_text(with, "fused_main_moments")) == own_text(kernel_text(base, "fused_main_moments")));
    }
    const md::ProgramSource off = md::assemble(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step));
    CHECK(count_of(off.text, "neighbour_at") == 0u);
}

namespace {

std::string nb_program(const std::string& text) {
    const ParsedModule pm(observe_toml("test.nbuser", "\"nb\""), {{"frag.clh", text.c_str()}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    return md::assemble(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"test.nbuser"})).text;
}

std::size_t line_count(const std::string& s) { return static_cast<std::size_t>(std::count(s.begin(), s.end(), '\n')); }

}

TEST_CASE("nb: the substitution skips comments and literals, as the access lexer does") {
    const std::string text =
        "// nb[k is a comment, unclosed\n"
        "/* nb[1 */\n"
        "const index_t m17b_y = nb[1]; /* nb[2] */\n"
        "if (m17b_y == n) { }\n";
    const std::string t = nb_program(text);
    CHECK(has(t, "// nb[k is a comment, unclosed\n"));
    CHECK(has(t, "/* nb[1 */\n"));
    CHECK(has(t, "const index_t m17b_y = neighbour_at(n, xyz, 1); /* nb[2] */\n"));
}

TEST_CASE("nb: blanks and line ends between nb and [ are accepted and no line is added or removed") {
    const std::string compact = "const index_t m17b_a = nb[1];\nconst index_t m17b_b = nb[2];\n\nif (m17b_a == m17b_b) { }\n";
    const std::string spread = "const index_t m17b_a = nb [1];\nconst index_t m17b_b = nb\n[2];\nif (m17b_a == m17b_b) { }\n";
    const std::string a = nb_program(compact), b = nb_program(spread);
    CHECK(line_count(a) == line_count(b));
    CHECK(count_of(b, "nb") == count_of(a, "nb"));
    CHECK(has(b, "const index_t m17b_a = neighbour_at( n, xyz, 1);"));
    CHECK(has(b, "const index_t m17b_b = neighbour_at(\n"));
    CHECK(has(b, "n, xyz, 2);"));
}

TEST_CASE("nb: a member named nb is not a use") {
    const std::string text =
        "m17b_x.nb[1] = 3;\n"
        "m17b_p->nb[2] = 4;\n"
        "const index_t m17b_y = nb[1];\n"
        "if (m17b_y == n) { }\n";
    const std::string t = nb_program(text);
    CHECK(has(t, "m17b_x.nb[1] = 3;"));
    CHECK(has(t, "m17b_p->nb[2] = 4;"));
    CHECK(has(t, "const index_t m17b_y = neighbour_at(n, xyz, 1);"));
}

TEST_CASE("nb: an nb inside an nb index is substituted too; a bare nb there is refused") {
    const std::string t = nb_program("const index_t m17b_y = nb[nb[1] == n ? 2 : 3];\nif (m17b_y == n) { }\n");
    CHECK(has(t, "const index_t m17b_y = neighbour_at(n, xyz, neighbour_at(n, xyz, 1) == n ? 2 : 3);"));
    try {
        (void)nb_program("const index_t m17b_y = nb[nb ? 1 : 2];\n");
        FAIL_CHECK("assemble accepted a bare nb inside an index");
    } catch (const turbolbm::Error& e) {
        CHECK(has(e.what(), "test.nbuser"));
        CHECK(has(e.what(), "frag.clh:1"));
    }
}

TEST_CASE("nb: only a real -> token marks a member: in a-->nb[0] the nb is a use") {
    const std::string t = nb_program("index_t m17b_c = 3;\nconst index_t m17b_y = m17b_c-->nb[0];\n");
    CHECK(has(t, "m17b_c-->neighbour_at(n, xyz, 0);"));
}

TEST_CASE("nb: the address of nb[k] is refused, a bitwise and is not") {
    const std::string t = nb_program("const index_t m17b_a = 6 & nb[1];\nconst index_t m17b_b = (m17b_a) & nb[2];\nif (m17b_a == m17b_b) { }\n");
    CHECK(has(t, "6 & neighbour_at(n, xyz, 1);"));
    try {
        (void)nb_program("const index_t m17b_a = nb[1];\nindex_t* m17b_q = &nb[2];\n");
        FAIL_CHECK("assemble accepted the address of nb[2]");
    } catch (const turbolbm::Error& e) {
        CHECK(has(e.what(), "test.nbuser"));
        CHECK(has(e.what(), "frag.clh:2"));
    }
}

TEST_CASE("nb: the group argument of the cell-type macros is skipped as the lexer skips it (a group may be named nb)") {
    const std::string in = "if (CELL_HAS(celltype, nb)) { m17b_x = CELL_GROUP(celltype, nb) + nb[1]; }\n";
    const std::string out = turbolbm::model::substitute_nb(in, "neighbour_at", "m", "f.clh");
    CHECK(out == "if (CELL_HAS(celltype, nb)) { m17b_x = CELL_GROUP(celltype, nb) + neighbour_at(n, xyz, 1); }\n");
}

TEST_CASE("nb: a bare nb is refused naming the module and the line") {
    try {
        (void)nb_program("const index_t m17b_y = nb[1];\nconst index_t m17b_z = nb;\n");
        FAIL_CHECK("assemble accepted a bare nb");
    } catch (const turbolbm::Error& e) {
        const std::string what = e.what();
        CHECK(has(what, "test.nbuser"));
        CHECK(has(what, "frag.clh:2"));
    }
}

TEST_CASE("nb: a fragment writing nb[1] is refused, naming the module and nb") {
    const ParsedModule pm(observe_toml("test.nbwrite", "", "", "\"nb[1]\""), {{"frag.clh", "nb[1] = n;\n"}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    for (const char* gen : {"streaming.inplace", "streaming.two_array"})
        for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
            INFO(gen << " " << wall_name(wall));
            try {
                (void)md::assemble(reg, config(kD3Q19, gen, wall, {"test.nbwrite"}));
                FAIL_CHECK("assemble accepted a fragment that writes nb[1]");
            } catch (const turbolbm::Error& e) {
                const std::string what = e.what();
                CHECK(has(what, "test.nbwrite"));
                CHECK(has(what, "nb"));
            }
        }
}
