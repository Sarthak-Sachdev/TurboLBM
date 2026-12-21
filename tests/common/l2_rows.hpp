#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace turbolbm_l2 {

enum class Lat : std::uint8_t { d2q9, d3q15, d3q19, d3q27 };
enum class Op : std::uint8_t { srt, trt, mrt };
enum class Store : std::uint8_t { f32, f16s, f16c };
enum class Wall : std::uint8_t { one_step, implicit };
enum class Bnd : std::uint8_t { plain, mw_ref, mw_local, pr_ref, pr_local };
enum class Frc : std::uint8_t { none, uniform, field };
enum class Extra : std::uint8_t { none, les };

struct MatrixRow {
    std::string id;
    Lat lat;
    Op op;
    Store store;
    Wall wall;
    Bnd bnd;
    Frc force;
    Extra extra;
};

inline const char* name(Lat v) {
    constexpr const char* n[] = {"d2q9", "d3q15", "d3q19", "d3q27"};
    return n[static_cast<unsigned>(v)];
}
inline const char* name(Op v) {
    constexpr const char* n[] = {"srt", "trt", "mrt"};
    return n[static_cast<unsigned>(v)];
}
inline const char* name(Store v) {
    constexpr const char* n[] = {"f32", "f16s", "f16c"};
    return n[static_cast<unsigned>(v)];
}
inline const char* name(Wall v) {
    constexpr const char* n[] = {"one_step", "implicit"};
    return n[static_cast<unsigned>(v)];
}
inline const char* name(Bnd v) {
    constexpr const char* n[] = {"plain", "mw_ref", "mw_local", "pr_ref", "pr_local"};
    return n[static_cast<unsigned>(v)];
}
inline const char* name(Frc v) {
    constexpr const char* n[] = {"none", "uniform", "field"};
    return n[static_cast<unsigned>(v)];
}
inline const char* name(Extra v) {
    constexpr const char* n[] = {"none", "les"};
    return n[static_cast<unsigned>(v)];
}

inline bool valid(const MatrixRow& r) {
    if (r.op == Op::mrt && r.lat == Lat::d3q27) return false;
    if (r.op == Op::mrt && r.extra == Extra::les) return false;
    if ((r.bnd == Bnd::pr_ref || r.bnd == Bnd::pr_local) && r.wall != Wall::one_step) return false;
    return true;
}

inline std::string label(const MatrixRow& r) {
    std::string s = r.id;
    for (const char* part : {name(r.lat), name(r.op), name(r.store), name(r.wall), name(r.bnd), name(r.force), name(r.extra)}) {
        s += ' ';
        s += part;
    }
    return s;
}

inline std::array<unsigned, 7> levels(const MatrixRow& r) {
    return {static_cast<unsigned>(r.lat), static_cast<unsigned>(r.op), static_cast<unsigned>(r.store), static_cast<unsigned>(r.wall),
            static_cast<unsigned>(r.bnd), static_cast<unsigned>(r.force), static_cast<unsigned>(r.extra)};
}

inline std::vector<MatrixRow> covering_rows() {
    using enum Lat;
    struct Entry { Lat l; Op c; Store s; Wall w; Bnd b; Frc f; Extra x; };
    constexpr Entry t[] = {
        {d2q9,  Op::srt, Store::f32,  Wall::one_step, Bnd::plain,    Frc::none,    Extra::none},
        {d2q9,  Op::trt, Store::f16s, Wall::implicit, Bnd::mw_ref,   Frc::uniform, Extra::les},
        {d3q15, Op::mrt, Store::f16c, Wall::implicit, Bnd::mw_local, Frc::field,   Extra::none},
        {d3q19, Op::srt, Store::f16s, Wall::one_step, Bnd::pr_ref,   Frc::field,   Extra::les},
        {d3q27, Op::trt, Store::f16c, Wall::one_step, Bnd::pr_local, Frc::none,    Extra::les},
        {d3q19, Op::mrt, Store::f32,  Wall::one_step, Bnd::mw_ref,   Frc::uniform, Extra::none},
        {d3q15, Op::trt, Store::f32,  Wall::implicit, Bnd::plain,    Frc::field,   Extra::les},
        {d3q27, Op::srt, Store::f16s, Wall::implicit, Bnd::mw_local, Frc::none,    Extra::none},
        {d3q15, Op::srt, Store::f16s, Wall::one_step, Bnd::pr_local, Frc::uniform, Extra::none},
        {d2q9,  Op::trt, Store::f16c, Wall::one_step, Bnd::pr_ref,   Frc::uniform, Extra::none},
        {d3q19, Op::srt, Store::f16c, Wall::implicit, Bnd::mw_ref,   Frc::none,    Extra::none},
        {d3q19, Op::trt, Store::f32,  Wall::one_step, Bnd::mw_local, Frc::uniform, Extra::les},
        {d2q9,  Op::mrt, Store::f32,  Wall::one_step, Bnd::pr_local, Frc::field,   Extra::none},
        {d3q15, Op::mrt, Store::f32,  Wall::one_step, Bnd::pr_ref,   Frc::none,    Extra::none},
        {d3q19, Op::mrt, Store::f16s, Wall::one_step, Bnd::plain,    Frc::uniform, Extra::none},
        {d3q27, Op::srt, Store::f32,  Wall::one_step, Bnd::mw_ref,   Frc::field,   Extra::none},
        {d3q27, Op::srt, Store::f16c, Wall::one_step, Bnd::plain,    Frc::uniform, Extra::none},
        {d2q9,  Op::srt, Store::f32,  Wall::one_step, Bnd::mw_local, Frc::none,    Extra::none},
        {d3q15, Op::srt, Store::f32,  Wall::one_step, Bnd::mw_ref,   Frc::none,    Extra::none},
        {d3q19, Op::srt, Store::f32,  Wall::one_step, Bnd::pr_local, Frc::none,    Extra::none},
        {d3q27, Op::srt, Store::f32,  Wall::one_step, Bnd::pr_ref,   Frc::none,    Extra::none},
    };
    std::vector<MatrixRow> rows;
    unsigned n = 0;
    for (const Entry& e : t) {
        char id[8];
        std::snprintf(id, sizeof id, "P%02u", ++n);
        rows.push_back({id, e.l, e.c, e.s, e.w, e.b, e.f, e.x});
    }
    return rows;
}

inline std::vector<MatrixRow> full_product() {
    std::vector<MatrixRow> rows;
    for (unsigned l = 0; l < 4; ++l)
        for (unsigned c = 0; c < 3; ++c)
            for (unsigned s = 0; s < 3; ++s)
                for (unsigned w = 0; w < 2; ++w)
                    for (unsigned b = 0; b < 5; ++b)
                        for (unsigned f = 0; f < 3; ++f)
                            for (unsigned x = 0; x < 2; ++x) {
                                MatrixRow r{"", static_cast<Lat>(l), static_cast<Op>(c), static_cast<Store>(s), static_cast<Wall>(w), static_cast<Bnd>(b),
                                            static_cast<Frc>(f), static_cast<Extra>(x)};
                                if (valid(r)) rows.push_back(r);
                            }
    return rows;
}

inline std::vector<MatrixRow> matrix_rows() {
    struct WB { Wall w; Bnd b; };
    constexpr WB wb[8] = {{Wall::one_step, Bnd::plain},  {Wall::one_step, Bnd::mw_ref},  {Wall::one_step, Bnd::mw_local}, {Wall::one_step, Bnd::pr_ref},
                          {Wall::one_step, Bnd::pr_local}, {Wall::implicit, Bnd::plain}, {Wall::implicit, Bnd::mw_ref},  {Wall::implicit, Bnd::mw_local}};
    struct FX { Frc f; Extra x; };
    constexpr FX fx[6] = {{Frc::none, Extra::none},    {Frc::uniform, Extra::none},    {Frc::field, Extra::none},
                          {Frc::none, Extra::les},     {Frc::uniform, Extra::les},     {Frc::field, Extra::les}};
    constexpr Frc fm[3] = {Frc::none, Frc::uniform, Frc::field};
    std::vector<MatrixRow> rows;
    unsigned n = 0;
    for (unsigned l = 0; l < 4; ++l)
        for (unsigned c = 0; c < 3; ++c)
            for (unsigned s = 0; s < 3; ++s)
                for (unsigned i = 0; i < 8; ++i) {
                    MatrixRow r{"", static_cast<Lat>(l), static_cast<Op>(c), static_cast<Store>(s), wb[i].w, wb[i].b, Frc::none, Extra::none};
                    if (!valid(r)) continue;
                    const unsigned k = l + c + s + i;
                    if (r.op == Op::mrt) {
                        r.force = fm[k % 3];
                        r.extra = Extra::none;
                    } else {
                        r.force = fx[k % 6].f;
                        r.extra = fx[k % 6].x;
                    }
                    char id[8];
                    std::snprintf(id, sizeof id, "M%03u", ++n);
                    r.id = id;
                    rows.push_back(std::move(r));
                }
    return rows;
}

inline std::vector<MatrixRow> select_rows(std::vector<MatrixRow> rows, std::string_view ids) {
    std::vector<std::string> wanted;
    std::size_t pos = 0;
    while (pos <= ids.size()) {
        std::size_t end = ids.find(';', pos);
        if (end == std::string_view::npos) end = ids.size();
        std::string_view part = ids.substr(pos, end - pos);
        while (!part.empty() && (part.front() == ' ' || part.front() == '\t')) part.remove_prefix(1);
        while (!part.empty() && (part.back() == ' ' || part.back() == '\t')) part.remove_suffix(1);
        if (!part.empty()) wanted.emplace_back(part);
        pos = end + 1;
    }
    if (wanted.empty()) return rows;
    std::vector<MatrixRow> out;
    for (MatrixRow& r : rows)
        for (const std::string& w : wanted)
            if (r.id == w) {
                out.push_back(std::move(r));
                break;
            }
    return out;
}

}
