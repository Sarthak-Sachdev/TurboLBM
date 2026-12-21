#include <algorithm>
#include <bit>
#include <cstdint>

#include "base/error.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/bench/internal.hpp"
#include "sim/bench/m114.hpp"

namespace turbolbm::sim::bench {

namespace {

const char* const kMrtLine = "s = s + P.mrt_q[k * Q + l] * delta[l];";
const char* const kD0Line = "const float D0 = f.rho - 1.0f;";

[[noreturn]] void refuse(const std::string& variant, const std::string& why) { throw Error(ErrorKind::InvalidArgument, "variant " + variant + ": " + why); }

std::vector<std::size_t> find_all(const std::string& text, const std::string& part) {
    std::vector<std::size_t> v;
    for (std::size_t p = text.find(part); p != std::string::npos; p = text.find(part, p + part.size())) v.push_back(p);
    return v;
}

void expect_count(const std::string& variant, std::size_t found, std::size_t expected, const std::string& what) {
    if (found == 0) refuse(variant, "the program has no " + what + " (pattern not found)");
    if (found != expected) refuse(variant, "found " + std::to_string(found) + " " + what + ", expected " + std::to_string(expected));
}

std::vector<std::string> split_lines(const std::string& t) {
    std::vector<std::string> v;
    std::size_t from = 0;
    while (from <= t.size()) {
        const std::size_t e = t.find('\n', from);
        if (e == std::string::npos) {
            v.push_back(t.substr(from));
            break;
        }
        v.push_back(t.substr(from, e - from));
        from = e + 1;
    }
    return v;
}

std::string join_lines(const std::vector<std::string>& v) {
    std::string t;
    for (std::size_t i = 0; i < v.size(); ++i) t += (i ? "\n" : "") + v[i];
    return t;
}

std::string indent_of(const std::string& line) { return line.substr(0, std::min(line.find_first_not_of(' '), line.size())); }
std::string stripped(const std::string& line) { return line.substr(std::min(line.find_first_not_of(' '), line.size())); }
bool starts(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

bool ident_char(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }

std::string replace_token(std::string s, const std::string& from, const std::string& to) {
    for (std::size_t p = 0; (p = s.find(from, p)) != std::string::npos;) {
        const bool left = p == 0 || !ident_char(s[p - 1]);
        const bool right = p + from.size() >= s.size() || !ident_char(s[p + from.size()]);
        if (left && right) {
            s.replace(p, from.size(), to);
            p += to.size();
        } else {
            p += from.size();
        }
    }
    return s;
}

std::string hexf(float v) {
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t e = (b >> 23) & 255u, m = b & 0x7fffffu;
    if (e == 255u) throw Error(ErrorKind::InvalidArgument, "a matrix entry is not finite");
    const bool neg = (b >> 31) != 0;
    if (e == 0u && m == 0u) return neg ? "-0.0f" : "0.0f";
    static const char* digit = "0123456789abcdef";
    std::string frac;
    const std::uint32_t f = m << 1;
    for (int i = 5; i >= 0; --i) frac += digit[(f >> (4 * i)) & 0xFu];
    while (!frac.empty() && frac.back() == '0') frac.pop_back();
    std::string s = neg ? "-0x" : "0x";
    s += e == 0u ? "0" : "1";
    if (!frac.empty()) s += "." + frac;
    s += "p" + std::to_string(e == 0u ? -126 : static_cast<int>(e) - 127) + "f";
    return s;
}

struct MrtRegion { std::size_t begin = 0, end = 0; std::string tail; };

MrtRegion mrt_region(const std::string& variant, const std::string& t, std::size_t line_at) {
    const std::string outer = "for (int k = 0; k < Q; k++) {";
    const std::size_t o = t.rfind(outer, line_at);
    if (o == std::string::npos) refuse(variant, "the collision loop of the MRT fragment is not in the expected form");
    const std::size_t begin = t.rfind('\n', o) + 1;
    const std::string head = t.substr(o + outer.size(), line_at - o - outer.size());
    if (head.find("float s = 0.0f;") == std::string::npos || head.find("for (int l = 0; l < Q; l++) {") == std::string::npos) refuse(variant, "the MRT sum loop is not in the expected form");
    const std::size_t t0 = t.find("f.pop[k] = f.pop[k] - s", line_at);
    if (t0 == std::string::npos) refuse(variant, "the MRT update statement was not found");
    const std::size_t t1 = t.find(';', t0);
    const std::size_t close = t1 == std::string::npos ? std::string::npos : t.find('}', t1);
    if (close == std::string::npos) refuse(variant, "the MRT loop is not closed");
    MrtRegion r;
    r.begin = begin;
    r.end = t.find('\n', close) == std::string::npos ? t.size() : t.find('\n', close);
    r.tail = t.substr(t0, t1 + 1 - t0);
    return r;
}

VariantResult mrt_literals(const std::string& variant, const std::string& text, const VariantInput& in, bool unrolled) {
    const std::vector<std::size_t> at = find_all(text, kMrtLine);
    expect_count(variant, at.size(), 2, "MRT collision loops (lean and writing kernel)");
    const std::size_t q = in.q;
    if (q == 0 || in.mrt_q.size() != q * q) refuse(variant, "the matrix has " + std::to_string(in.mrt_q.size()) + " entries, " + std::to_string(q * q) + " needed");
    VariantResult r;
    r.text = text;
    for (std::size_t n = at.size(); n-- > 0;) {
        const MrtRegion g = mrt_region(variant, r.text, at[n]);
        const std::string ind = indent_of(r.text.substr(g.begin, r.text.find('\n', g.begin) - g.begin));
        std::string repl;
        if (unrolled) {
            for (std::size_t k = 0; k < q; ++k) {
                repl += ind + "{\n" + ind + "    float s = 0.0f;\n";
                for (std::size_t l = 0; l < q; ++l) repl += ind + "    s = s + " + hexf(in.mrt_q[k * q + l]) + " * delta[" + std::to_string(l) + "];\n";
                std::string tail = g.tail;
                for (std::size_t p = 0; (p = tail.find("[k]", p)) != std::string::npos;) tail.replace(p, 3, "[" + std::to_string(k) + "]");
                repl += ind + "    " + tail + "\n" + ind + "}" + (k + 1 < q ? "\n" : "");
            }
        } else {
            repl = ind + "const float qm[Q * Q] = {\n";
            for (std::size_t k = 0; k < q; ++k) {
                repl += ind + "    ";
                for (std::size_t l = 0; l < q; ++l) repl += hexf(in.mrt_q[k * q + l]) + (k + 1 < q || l + 1 < q ? ", " : "");
                repl += "\n";
            }
            repl += ind + "};\n" + r.text.substr(g.begin, g.end - g.begin);
            const std::size_t line = repl.find(kMrtLine);
            repl.replace(line, std::string(kMrtLine).size(), "s = s + qm[k * Q + l] * delta[l];");
        }
        r.text.replace(g.begin, g.end - g.begin, repl);
    }
    r.replacements = at.size();
    return r;
}

VariantResult nb_in_branch(const std::string& variant, const std::string& text) {
    const std::string decl = "const index_t nb[Q] = { ";
    const std::vector<std::size_t> at = find_all(text, decl);
    expect_count(variant, at.size(), 3, "nb arrays (lean, writing and moments kernel)");
    std::vector<std::string> elems;
    for (const std::size_t p : at) {
        const std::size_t b = p + decl.size(), e = text.find(" };", b);
        if (e == std::string::npos) refuse(variant, "an nb array is not closed");
        std::vector<std::string> v;
        int depth = 0;
        std::string cur;
        for (std::size_t i = b; i < e; ++i) {
            const char c = text[i];
            if (c == '(') ++depth;
            if (c == ')') --depth;
            if (c == ',' && depth == 0) {
                v.push_back(detail::trim(cur));
                cur.clear();
            } else {
                cur += c;
            }
        }
        v.push_back(detail::trim(cur));
        if (elems.empty()) elems = v;
        else if (elems != v) refuse(variant, "the nb arrays of the kernels differ");
    }
    VariantResult r;
    std::size_t uses = 0;
    for (std::size_t i = 0; i < text.size();) {
        if (text.compare(i, decl.size(), decl) == 0) {
            const std::size_t ls = r.text.rfind('\n');
            r.text.erase(ls == std::string::npos ? 0 : ls + 1);
            const std::size_t nl = text.find('\n', i);
            i = nl == std::string::npos ? text.size() : nl + 1;
            continue;
        }
        if (text.compare(i, 3, "nb[") == 0 && (i == 0 || !ident_char(text[i - 1]))) {
            int depth = 1;
            std::size_t j = i + 3;
            while (j < text.size() && depth > 0) {
                if (text[j] == '[') ++depth;
                if (text[j] == ']') --depth;
                ++j;
            }
            if (depth != 0) refuse(variant, "an nb index is not closed");
            r.text += "neighbour_at(n, xyz, " + text.substr(i + 3, j - i - 4) + ")";
            ++uses;
            i = j;
            continue;
        }
        r.text += text[i++];
    }
    if (uses == 0) refuse(variant, "no use of the nb array");
    std::string helper = "__attribute__((always_inline))\nstatic inline index_t neighbour_at(const index_t n, const uint4 xyz, const int k)\n{\n    switch (k) {\n";
    for (std::size_t k = 0; k < elems.size(); ++k) helper += "        case " + std::to_string(k) + ": return " + elems[k] + ";\n";
    helper += "        default: return n;\n    }\n}\n\n";
    const std::size_t first = r.text.find("/* ==== kernel ");
    if (first == std::string::npos) refuse(variant, "the program has no kernel marker to put the helper before");
    r.text.insert(first, helper);
    r.replacements = at.size();
    return r;
}

VariantResult smag_shared_tau(const std::string& variant, const std::string& text) {
    const std::string marker = "/* ==== kernel ";
    const std::string smag = "f.omega = P.omega * (tau0 / tau);";
    const std::string trt = "(1.0f / f.omega - 0.5f)";
    const std::vector<std::size_t> kernels = find_all(text, marker);
    VariantResult r;
    std::size_t regions = 0;
    for (std::size_t i = 0; i < kernels.size(); ++i) {
        const std::size_t b = kernels[i], e = i + 1 < kernels.size() ? kernels[i + 1] : text.size();
        std::string chunk = text.substr(b, e - b);
        const std::size_t s = chunk.find(smag), c = chunk.find(trt);
        if (s != std::string::npos && c != std::string::npos && s < c) {
            chunk.replace(c, trt.size(), "(tau_shared - 0.5f)");
            chunk.replace(s, smag.size(), smag + "\n        tau_shared = tau;");
            const std::size_t rel = chunk.find("/* 9 relaxation */");
            if (rel == std::string::npos) refuse(variant, "the relaxation stage was not found in a kernel");
            chunk.insert(chunk.rfind('\n', rel) + 1, "    float tau_shared = 0.0f;\n");
            ++regions;
        }
        r.text += (i == 0 ? text.substr(0, b) : std::string()) + chunk;
    }
    expect_count(variant, regions, 2, "kernels with the subgrid model followed by the TRT collision (lean and writing kernel)");
    r.replacements = regions;
    return r;
}

VariantResult rho_probe(const std::string& variant, const std::string& text, bool only_writing = false) {
    std::vector<std::size_t> at = find_all(text, kD0Line);
    expect_count(variant, at.size(), 4, "equilibrium fragments (lean, writing, moments kernel and the equilibrium function)");
    if (only_writing) {
        std::vector<std::size_t> w;
        for (const std::size_t p : at) {
            const std::string marker = "/* ==== kernel ";
            const std::size_t k = text.rfind(marker, p);
            if (k != std::string::npos && text.compare(k + marker.size(), 18, "fused_main_writing") == 0) w.push_back(p);
        }
        if (w.empty()) refuse(variant, "the program has no equilibrium fragment in the writing kernel (pattern not found)");
        at = w;
    }
    VariantResult r;
    r.text = text;
    for (std::size_t n = at.size(); n-- > 0;) {
        const std::size_t p = at[n];
        const std::size_t kernel = r.text.rfind("/* ==== kernel ", p), func = r.text.rfind("/* ==== equilibrium functions", p);
        const std::size_t ls = r.text.rfind('\n', p) + 1;
        const std::string ind = r.text.substr(ls, p - ls);
        std::string repl;
        if (func != std::string::npos && (kernel == std::string::npos || func > kernel)) {
            repl = "const float D0 = (f.rho - 1.0f);";
        } else {
            repl = "float s_probe = f.pop[0];\n" + ind + "for (int k = 1; k < Q; k++) s_probe = s_probe + f.pop[k];\n" + ind + "const float D0 = f.prescribed ? f.rho - 1.0f : s_probe;";
        }
        r.text.replace(p, std::string(kD0Line).size(), repl);
    }
    r.replacements = at.size();
    return r;
}

const turbolbm::Lattice& lattice_of_q(const std::string& variant, std::uint32_t q) {
    for (const char* n : {"d2q9", "d3q15", "d3q19", "d3q27"})
        if (static_cast<std::uint32_t>(turbolbm::lattice(n).q) == q) return turbolbm::lattice(n);
    refuse(variant, "no hydrodynamic lattice with q = " + std::to_string(q));
}

std::string fnum_s(int c) { return c == 0 ? "0.0f" : (c > 0 ? "1.0f" : "-1.0f"); }
std::string hnum_s(int c) { return c == 0 ? "0.0f" : (c > 0 ? "0.5f" : "-0.5f"); }

template <class F>
std::string table(const char* name, const turbolbm::Lattice& lat, F value) {
    std::string t = std::string("const float ") + name + "[Q] = { ";
    for (int k = 0; k < lat.q; ++k) t += (k ? ", " : "") + (k == 0 ? std::string("0.0f") : value(k));
    return t + " };";
}

constexpr const char* kNbCall = "neighbour_at(n, xyz, ";

VariantResult force_variant(const std::string& variant, const std::string& text, const VariantInput& in, bool loop) {
    if (text.find("neighbour_at_2(") != std::string::npos) refuse(variant, "the program has more than one neighbour function (the variant uses the first one only)");
    const turbolbm::Lattice& lat = lattice_of_q(variant, in.q);
    const std::size_t q = in.q;
    const std::size_t kernels = find_all(text, "KERNEL void force_").size();
    if (kernels != 1) expect_count(variant, kernels, 1, "force kernels");
    const std::vector<std::string> L = split_lines(text);
    std::size_t kb = 0;
    while (kb < L.size() && !starts(L[kb], "KERNEL void force_f(")) ++kb;
    if (kb == L.size()) refuse(variant, "the program has no force kernel for the set f (pattern not found)");
    std::size_t w1 = kb;
    while (w1 < L.size() && !starts(stripped(L[w1]), "const celltype_t w1 = ")) ++w1;
    if (w1 == L.size()) refuse(variant, "the link tests of the force kernel were not found");
    const std::string ind = indent_of(L[w1]);
    for (std::size_t k = 1; k < q; ++k) {
        const std::size_t a = w1 + 2 * (k - 1);
        if (a + 1 >= L.size() || !starts(stripped(L[a]), "const celltype_t w" + std::to_string(k) + " = ") || !starts(stripped(L[a + 1]), "const bool b" + std::to_string(k) + " = "))
            refuse(variant, "the link tests of the force kernel are not in the expected form");
    }
    const std::size_t any = w1 + 2 * (q - 1), po = any + 1, blocks = any + 4;
    if (blocks + 27 * (q - 1) + 1 >= L.size() || !starts(stripped(L[any]), "if (b1 || b2") || !starts(stripped(L[po]), "float po[") || stripped(L[any + 3]) != "float rw = 1.0f;")
        refuse(variant, "the force kernel has a density fragment or another layout (only the plain wall force pass is transformed)");
    for (std::size_t k = 1; k < q; ++k) {
        const std::size_t a = blocks + 27 * (k - 1);
        const std::string K = std::to_string(k);
        if (stripped(L[a]) != "if (b" + K + ") {" || stripped(L[a + 1]) != "float ux = 0.0f, uy = 0.0f, uz = 0.0f;" || stripped(L[a + 2]) != "const float fo = po[" + K + "];" ||
            !starts(stripped(L[a + 10]), "const float rx = ((float)((int)xyz.x + fp_ox) + ") || stripped(L[a + 25]) != "turbolbm_acc(&a12_lo, &a12_hi, 1l);" || stripped(L[a + 26]) != "}")
            refuse(variant, "link block " + K + " of the force kernel is not in the expected form (line '" + stripped(L[a + 10]) + "' / '" + stripped(L[a + 25]) + "')");
    }
    auto cx = [&](int k, int a) { return lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]; };
    auto wf = [&](int k) { return static_cast<float>(lat.w[static_cast<std::size_t>(k)]); };
    auto tw = [&](int k, int a) { return 2.0f * wf(k) * static_cast<float>(cx(k, a)); };
    const std::string bline = stripped(L[w1 + 1]);

    std::vector<std::string> out(L.begin(), L.begin() + static_cast<std::ptrdiff_t>(w1));
    if (loop) {
        auto add = [&](const std::string& s) { out.push_back(ind + s); };
        add("uint bm = 0u;");
        add("for (int k = 1; k < Q; k++) {");
        add(std::string("    const celltype_t w = fld_celltype_ld(fld_celltype, (ulong)") + kNbCall + "k));");
        std::string test = replace_token(bline.substr(bline.find('=') + 2), "w1", "w");
        const std::string nb1s = std::string(kNbCall) + "1)";
        const std::size_t nb1 = test.find(nb1s);
        if (nb1 != std::string::npos) test.replace(nb1, nb1s.size(), std::string(kNbCall) + "k)");
        add("    const bool b = " + test);
        add("    bm = bm | (b ? (1u << k) : 0u);");
        add("}");
        add("if (bm != 0u) {");
        for (std::size_t i = po; i < blocks; ++i) out.push_back(L[i]);
        const std::string in2 = ind + "    ";
        out.push_back(in2 + table("lcx", lat, [&](int k) { return fnum_s(cx(k, 0)); }));
        out.push_back(in2 + table("lcy", lat, [&](int k) { return fnum_s(cx(k, 1)); }));
        out.push_back(in2 + table("lcz", lat, [&](int k) { return fnum_s(cx(k, 2)); }));
        out.push_back(in2 + table("lw", lat, [&](int k) { return hexf(wf(k)); }));
        out.push_back(in2 + table("lhx", lat, [&](int k) { return hnum_s(cx(k, 0)); }));
        out.push_back(in2 + table("lhy", lat, [&](int k) { return hnum_s(cx(k, 1)); }));
        out.push_back(in2 + table("lhz", lat, [&](int k) { return hnum_s(cx(k, 2)); }));
        out.push_back(in2 + table("ltx", lat, [&](int k) { return hexf(tw(k, 0)); }));
        out.push_back(in2 + table("lty", lat, [&](int k) { return hexf(tw(k, 1)); }));
        out.push_back(in2 + table("ltz", lat, [&](int k) { return hexf(tw(k, 2)); }));
        const char* body[] = {
            "for (int k = 1; k < Q; k++) {",
            "    if (((bm >> k) & 1u) != 0u) {",
            "        float ux = 0.0f, uy = 0.0f, uz = 0.0f;",
            "        const float fo = po[k];",
            "        const float cu = lcx[k] * ux + lcy[k] * uy + lcz[k] * uz;",
            "        const float fb = fo - 6.0f * lw[k] * rw * cu;",
            "        const float sp = fo + fb;",
            "        const float dm = fo - fb;",
            "        const float px = sp * lcx[k] - dm * ux;",
            "        const float py = sp * lcy[k] - dm * uy;",
            "        const float pz = sp * lcz[k] - dm * uz;",
            "        const float rx = ((float)((int)xyz.x + fp_ox) + lhx[k]) - fp_rx;",
            "        const float ry = ((float)((int)xyz.y + fp_oy) + lhy[k]) - fp_ry;",
            "        const float rz = ((float)((int)xyz.z + fp_oz) + lhz[k]) - fp_rz;",
            "        turbolbm_acc(&a0_lo, &a0_hi, turbolbm_fx(px, fp_sf, &bad));",
            "        turbolbm_acc(&a1_lo, &a1_hi, turbolbm_fx(py, fp_sf, &bad));",
            "        turbolbm_acc(&a2_lo, &a2_hi, turbolbm_fx(pz, fp_sf, &bad));",
            "        turbolbm_acc(&a3_lo, &a3_hi, turbolbm_fx(ry * pz - rz * py, fp_st, &bad));",
            "        turbolbm_acc(&a4_lo, &a4_hi, turbolbm_fx(rz * px - rx * pz, fp_st, &bad));",
            "        turbolbm_acc(&a5_lo, &a5_hi, turbolbm_fx(rx * py - ry * px, fp_st, &bad));",
            "        turbolbm_acc(&a6_lo, &a6_hi, turbolbm_fx(ltx[k], fp_sf, &bad));",
            "        turbolbm_acc(&a7_lo, &a7_hi, turbolbm_fx(lty[k], fp_sf, &bad));",
            "        turbolbm_acc(&a8_lo, &a8_hi, turbolbm_fx(ltz[k], fp_sf, &bad));",
            "        turbolbm_acc(&a9_lo, &a9_hi, turbolbm_fx(ry * ltz[k] - rz * lty[k], fp_st, &bad));",
            "        turbolbm_acc(&a10_lo, &a10_hi, turbolbm_fx(rz * ltx[k] - rx * ltz[k], fp_st, &bad));",
            "        turbolbm_acc(&a11_lo, &a11_hi, turbolbm_fx(rx * lty[k] - ry * ltx[k], fp_st, &bad));",
            "        turbolbm_acc(&a12_lo, &a12_hi, 1l);",
            "    }",
            "}"};
        for (const char* s : body) out.push_back(in2 + s);
    } else {
        for (std::size_t i = w1; i < blocks; ++i) out.push_back(L[i]);
        const std::string in2 = ind + "    ";
        for (std::size_t k = 1; k < q; ++k) {
            const int ki = static_cast<int>(k);
            out.push_back(ind + "if (b" + std::to_string(k) + ") {");
            out.push_back(in2 + "turbolbm_fp_link(al, ah, &bad, po[" + std::to_string(k) + "], rw, " + fnum_s(cx(ki, 0)) + ", " + fnum_s(cx(ki, 1)) + ", " + fnum_s(cx(ki, 2)) + ", " + hexf(wf(ki)) + ", " + hnum_s(cx(ki, 0)) + ", " +
                          hnum_s(cx(ki, 1)) + ", " + hnum_s(cx(ki, 2)) + ", " + hexf(tw(ki, 0)) + ", " + hexf(tw(ki, 1)) + ", " + hexf(tw(ki, 2)) + ", xyz, fp_ox, fp_oy, fp_oz, fp_rx, fp_ry, fp_rz, fp_sf, fp_st);");
            out.push_back(ind + "}");
        }
    }
    for (std::size_t i = blocks + 27 * (q - 1); i < L.size(); ++i) out.push_back(L[i]);
    if (!loop) {
        std::size_t decl = 0;
        for (std::size_t i = kb; i < out.size(); ++i)
            if (stripped(out[i]) == "ulong a0_lo = 0ul, a0_hi = 0ul;") decl = i;
        if (decl == 0) refuse(variant, "the accumulator declarations of the force kernel were not found");
        out.erase(out.begin() + static_cast<std::ptrdiff_t>(decl), out.begin() + static_cast<std::ptrdiff_t>(decl) + 13);
        out.insert(out.begin() + static_cast<std::ptrdiff_t>(decl), {std::string("    ulong al[13], ah[13];"), std::string("    for (int c = 0; c < 13; c++) { al[c] = 0ul; ah[c] = 0ul; }")});
        for (std::size_t i = decl + 2; i < out.size(); ++i)
            for (int cc = 12; cc >= 0; --cc) {
                out[i] = replace_token(out[i], "a" + std::to_string(cc) + "_lo", "al[" + std::to_string(cc) + "]");
                out[i] = replace_token(out[i], "a" + std::to_string(cc) + "_hi", "ah[" + std::to_string(cc) + "]");
            }
        const char* helper[] = {
            "__attribute__((always_inline))",
            ("static inline void turbolbm_fp_link(ulong* al, ulong* ah, uint* bad, const float fo, const float rw, const float cx, const float cy, const float cz, const float w, const float hx, const float hy, const float hz, const float tx, const float ty, "
            "const float tz, const uint4 xyz, const int fp_ox, const int fp_oy, const int fp_oz, const float fp_rx, const float fp_ry, const float fp_rz, const int fp_sf, const int fp_st)"),
            "{",
            "    float ux = 0.0f, uy = 0.0f, uz = 0.0f;",
            "    const float cu = cx * ux + cy * uy + cz * uz;",
            "    const float fb = fo - 6.0f * w * rw * cu;",
            "    const float sp = fo + fb;",
            "    const float dm = fo - fb;",
            "    const float px = sp * cx - dm * ux;",
            "    const float py = sp * cy - dm * uy;",
            "    const float pz = sp * cz - dm * uz;",
            "    const float rx = ((float)((int)xyz.x + fp_ox) + hx) - fp_rx;",
            "    const float ry = ((float)((int)xyz.y + fp_oy) + hy) - fp_ry;",
            "    const float rz = ((float)((int)xyz.z + fp_oz) + hz) - fp_rz;",
            "    turbolbm_acc(&al[0], &ah[0], turbolbm_fx(px, fp_sf, bad));",
            "    turbolbm_acc(&al[1], &ah[1], turbolbm_fx(py, fp_sf, bad));",
            "    turbolbm_acc(&al[2], &ah[2], turbolbm_fx(pz, fp_sf, bad));",
            "    turbolbm_acc(&al[3], &ah[3], turbolbm_fx(ry * pz - rz * py, fp_st, bad));",
            "    turbolbm_acc(&al[4], &ah[4], turbolbm_fx(rz * px - rx * pz, fp_st, bad));",
            "    turbolbm_acc(&al[5], &ah[5], turbolbm_fx(rx * py - ry * px, fp_st, bad));",
            "    turbolbm_acc(&al[6], &ah[6], turbolbm_fx(tx, fp_sf, bad));",
            "    turbolbm_acc(&al[7], &ah[7], turbolbm_fx(ty, fp_sf, bad));",
            "    turbolbm_acc(&al[8], &ah[8], turbolbm_fx(tz, fp_sf, bad));",
            "    turbolbm_acc(&al[9], &ah[9], turbolbm_fx(ry * tz - rz * ty, fp_st, bad));",
            "    turbolbm_acc(&al[10], &ah[10], turbolbm_fx(rz * tx - rx * tz, fp_st, bad));",
            "    turbolbm_acc(&al[11], &ah[11], turbolbm_fx(rx * ty - ry * tx, fp_st, bad));",
            "    turbolbm_acc(&al[12], &ah[12], 1l);",
            "}"};
        std::size_t k0 = 0;
        while (k0 < out.size() && !starts(out[k0], "KERNEL void force_f(")) ++k0;
        for (const char* s : helper) out.insert(out.begin() + static_cast<std::ptrdiff_t>(k0++), std::string(s));
    }
    VariantResult r;
    r.text = join_lines(out);
    r.replacements = 1;
    return r;
}

}

std::vector<std::string> test_variant_names() { return {"force_loop_wrong_sign", "rho_unrounded_probe_writing", "rho_sum_reversed_moments"}; }

std::vector<std::string> variant_names() {
    return {"private_literals", "unrolled_literals", "nb_in_branch", "smag_shared_tau", "force_loop", "force_helper", "rho_unrounded_probe"};
}

VariantResult apply_variant(std::string_view name_view, std::string_view program_text, const VariantInput& in) {
    const std::string name(name_view), text(program_text);
    if (name == "private_literals") return mrt_literals(name, text, in, false);
    if (name == "unrolled_literals") return mrt_literals(name, text, in, true);
    if (name == "nb_in_branch") return nb_in_branch(name, text);
    if (name == "smag_shared_tau") return smag_shared_tau(name, text);
    if (name == "force_loop") return force_variant(name, text, in, true);
    if (name == "force_helper") return force_variant(name, text, in, false);
    if (name == "rho_unrounded_probe") return rho_probe(name, text);
    if (name == "rho_unrounded_probe_writing") return rho_probe(name, text, true);
    if (name == "rho_sum_reversed_moments") {
        const std::string marker = "/* ==== kernel fused_main_moments";
        expect_count(name, find_all(text, marker).size(), 1, "moments kernels");
        VariantResult r;
        r.text = text;
        const std::size_t k = r.text.find(marker);
        const std::size_t end = r.text.find("/* ==== kernel ", k + marker.size());
        const std::string from = "float s = f.pop[0];\n";
        const std::string loop = "for (int k = 1; k < Q; k++) s = s + f.pop[k];";
        const std::size_t p = r.text.find(from, k);
        if (p == std::string::npos || p > end) refuse(name, "the density sum of the moments kernel was not found");
        const std::size_t q = r.text.find(loop, p);
        if (q == std::string::npos || q > end) refuse(name, "the density sum loop of the moments kernel was not found");
        const std::size_t ls = r.text.rfind('\n', p) + 1;
        const std::string ind = r.text.substr(ls, p - ls);
        r.text.replace(p, q + loop.size() - p, "float s = f.pop[Q - 1];\n" + ind + "for (int k = Q - 2; k >= 0; k--) s = s + f.pop[k];");
        r.replacements = 1;
        return r;
    }
    if (name == "force_loop_wrong_sign") {
        VariantResult r = force_variant(name, text, in, true);
        const std::string px = "turbolbm_fx(px, fp_sf, &bad)";
        const std::size_t p = r.text.find(px);
        if (p == std::string::npos) refuse(name, "the force sum was not found");
        r.text.replace(p, px.size(), "turbolbm_fx(-px, fp_sf, &bad)");
        return r;
    }
    throw Error(ErrorKind::InvalidArgument, "variant " + name + ": unknown source variant");
}

}
