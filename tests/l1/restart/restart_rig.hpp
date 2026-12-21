#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "model/collision/mrt.hpp"
#include "model/gen_storage/f16c_soft.hpp"
#include "model/gen_storage/f16s_soft.hpp"
#include "reference/pair_rig.hpp"
#include "sim/core/driver.hpp"

namespace turbolbm_m18 {

using namespace turbolbm_m13b;

inline std::vector<Row> matrix_m() {
    std::vector<Row> rows;
    for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit})
        for (const LatSpec& l : lattices()) {
            rows.push_back({l, Coll::srt, md::Elem::f32, mode});
            if (std::string_view(l.name) == "d2q9" || std::string_view(l.name) == "d3q19") {
                rows.push_back({l, Coll::srt, md::Elem::f16s, mode});
                rows.push_back({l, Coll::srt, md::Elem::f16c, mode});
            }
        }
    return rows;
}

inline std::vector<Row> matrix_m_restart() {
    std::vector<Row> rows;
    for (const Row& r : matrix_m())
        if (r.storage != md::Elem::f16c) rows.push_back(r);
    return rows;
}
inline std::uint64_t alternating_t0(std::size_t row_index, std::size_t generator_index) { return 5u + static_cast<std::uint64_t>((row_index + generator_index) % 2u); }

inline bool one_step(const Row& r) { return r.mode == md::WallMode::one_step; }

enum class Extra : std::uint8_t { none, smagorinsky };

struct Case {
    Row row;
    const char* module = "streaming.inplace";
    Extra extra = Extra::none;
    std::vector<double> mrt_q;

    bool two_array() const { return std::string_view(module) == "streaming.two_array"; }
    std::string name() const {
        return label(row) + (two_array() ? " two_array" : " inplace") + (extra == Extra::smagorinsky ? " smagorinsky+nu_t" : "");
    }
};

inline const char* const kInplace = "streaming.inplace";
inline const char* const kTwoArray = "streaming.two_array";

inline md::ModelConfig config_of_case(const Case& c) {
    md::ModelConfig cfg = config_of(c.row, c.module, c.mrt_q);
    if (c.extra == Extra::smagorinsky) {
        const auto at = std::find(cfg.modules.begin(), cfg.modules.end(), "force.uniform");
        REQUIRE(at != cfg.modules.end());
        const auto next = cfg.modules.insert(at, "subgrid.smagorinsky");
        cfg.modules.insert(next + 1, "subgrid.nu_t");
        cfg.params["les_cs"] = md::ParamValue{{0.17}, false};
    }
    return cfg;
}

inline std::vector<double> mrt_matrix_of(const LatSpec& lat) {
    md::MrtRates rates;
    rates.omega = 1.6;
    return md::mrt_collision_matrix(turbolbm::lattice(lat.name), rates);
}

inline std::unique_ptr<Side> make_side(const Case& c) { return std::make_unique<Side>(config_of_case(c)); }

inline std::uint32_t bits_of(float f) { return std::bit_cast<std::uint32_t>(f); }
inline float float_of(std::uint32_t b) { return std::bit_cast<float>(b); }
inline std::vector<std::uint32_t> bits_of(const std::vector<float>& v) {
    std::vector<std::uint32_t> b(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) b[i] = bits_of(v[i]);
    return b;
}

inline std::uint32_t decode_bits(md::Elem storage, std::uint32_t raw) {
    switch (storage) {
        case md::Elem::f16s: return md::f16s_soft_decode(static_cast<std::uint16_t>(raw));
        case md::Elem::f16c: return md::f16c_soft_decode(static_cast<std::uint16_t>(raw));
        default: return raw;
    }
}

inline const std::vector<std::uint16_t>& unique_patterns(md::Elem storage) {
    static std::array<std::vector<std::uint16_t>, 2> cache;
    REQUIRE((storage == md::Elem::f16s || storage == md::Elem::f16c));
    std::vector<std::uint16_t>& v = cache[storage == md::Elem::f16s ? 0 : 1];
    if (v.empty()) {
        for (std::uint32_t h = 1; h < 65536u; ++h) {
            if (h == 0x8000u) continue;
            const std::uint32_t d = storage == md::Elem::f16s ? md::f16s_soft_decode(static_cast<std::uint16_t>(h)) : md::f16c_soft_decode(static_cast<std::uint16_t>(h));
            const float f = float_of(d);
            if (!std::isfinite(f)) continue;
            const std::uint32_t back = storage == md::Elem::f16s ? md::f16s_soft_encode(d) : md::f16c_soft_encode(d);
            if (back != h) continue;
            v.push_back(static_cast<std::uint16_t>(h));
        }
    }
    return v;
}

using Trace = std::vector<std::vector<float>>;

inline Trace trace_incoming(sm::Driver& d, std::uint32_t n) {
    Trace t;
    t.push_back(d.incoming("f"));
    for (std::uint32_t i = 0; i < n; ++i) {
        d.run(1, "lean");
        t.push_back(d.incoming("f"));
    }
    return t;
}

inline std::size_t trace_diff(const Trace& a, const Trace& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        INFO("trace entry " << i);
        d += differing(a[i], b[i]);
    }
    return d;
}

inline std::size_t trace_diff_count(const Trace& a, const Trace& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) {
            d += a[i].size() + b[i].size() + 1;
            continue;
        }
        for (std::size_t j = 0; j < a[i].size(); ++j) d += bits_of(a[i][j]) != bits_of(b[i][j]) ? 1u : 0u;
    }
    return d;
}

inline std::vector<std::byte>* field_of(sm::RawState& s, const std::string& name) {
    for (auto& f : s.fields)
        if (f.first == name) return &f.second;
    return nullptr;
}
inline const std::vector<std::byte>* field_of(const sm::RawState& s, const std::string& name) {
    for (const auto& f : s.fields)
        if (f.first == name) return &f.second;
    return nullptr;
}

inline std::size_t raw_state_diff(const sm::RawState& a, const sm::RawState& b) {
    std::size_t d = 0;
    const auto note = [&](const std::string& what) {
        if (d++ == 0) MESSAGE("raw states differ first in " << what);
    };
    if (a.step != b.step) note("step");
    if (a.parity.size() != b.parity.size()) note("parity count");
    else
        for (std::size_t i = 0; i < a.parity.size(); ++i)
            if (a.parity[i] != b.parity[i]) note("parity of " + a.parity[i].first);
    if (a.valid.size() != b.valid.size()) note("valid count");
    else
        for (std::size_t i = 0; i < a.valid.size(); ++i)
            if (a.valid[i] != b.valid[i]) note("valid time of " + a.valid[i].first);
    if (a.fields.size() != b.fields.size()) {
        note("field count");
    } else {
        for (std::size_t i = 0; i < a.fields.size(); ++i) {
            if (a.fields[i].first != b.fields[i].first) note("field name " + a.fields[i].first);
            else if (a.fields[i].second.size() != b.fields[i].second.size()) note("size of field " + a.fields[i].first);
            else if (!a.fields[i].second.empty() && std::memcmp(a.fields[i].second.data(), b.fields[i].second.data(), a.fields[i].second.size()) != 0)
                note("bytes of field " + a.fields[i].first);
        }
    }
    return d;
}

inline std::uint8_t parity_of(const sm::RawState& s, const std::string& set = "f") {
    for (const auto& p : s.parity)
        if (p.first == set) return p.second;
    FAIL("no parity entry for set " << set);
    return 0;
}

inline std::vector<std::uint32_t> output_bits(sm::Driver& d, bool nu_t) {
    std::vector<std::uint32_t> out;
    for (const char* name : {"rho", "u"}) {
        const std::vector<float> f = turbolbm_m09b::floats_of(d.read_field(name));
        const std::vector<std::uint32_t> b = bits_of(f);
        out.insert(out.end(), b.begin(), b.end());
    }
    if (nu_t) {
        const std::vector<std::uint32_t> b = bits_of(turbolbm_m09b::floats_of(d.read_field("nu_t")));
        out.insert(out.end(), b.begin(), b.end());
    }
    return out;
}

}
