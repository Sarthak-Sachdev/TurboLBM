#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "force_rig.hpp"
#include "sim_core/m12b_rig.hpp"

namespace turbolbm_m19b {

using ForceResults = std::vector<sm::ForceResult>;

inline sm::ForceBody ser_id(std::uint32_t id, std::optional<std::array<double, 3>> R = std::nullopt) {
    sm::ForceBody b;
    b.id = id;
    b.R = R;
    return b;
}
inline sm::ForceBody ser_user(std::uint32_t user, std::optional<std::array<double, 3>> R = std::nullopt) {
    sm::ForceBody b;
    b.user = user;
    b.R = R;
    return b;
}

inline bool ser_same(const sm::ForceResult& a, const sm::ForceResult& b) {
    const auto bits_equal = [](const std::array<double, 3>& x, const std::array<double, 3>& y) { return std::memcmp(x.data(), y.data(), sizeof(double) * 3) == 0; };
    if (a.step != b.step || a.links != b.links || !(a.R == b.R) || a.s_force != b.s_force || a.s_torque != b.s_torque) return false;
    if (!bits_equal(a.force, b.force) || !bits_equal(a.torque, b.torque) || !bits_equal(a.force_rel, b.force_rel) || !bits_equal(a.torque_rel, b.torque_rel)) return false;
    for (std::size_t k = 0; k < 12; ++k)
        if (!(a.raw[k] == b.raw[k])) return false;
    return true;
}
inline bool ser_same(const ForceResults& a, const ForceResults& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!ser_same(a[i], b[i])) return false;
    return true;
}

inline sm::ForceSeries ser_series(const std::string& set, const std::vector<sm::ForceBody>& bodies, std::uint64_t start, std::uint64_t every, std::uint32_t flush) {
    sm::ForceSeries s;
    s.set = set;
    s.bodies = bodies;
    s.start = start;
    s.every = every;
    s.flush = flush;
    return s;
}

struct Thrown {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string what;
    bool invalid() const { return thrown && kind == turbolbm::ErrorKind::InvalidArgument; }
    bool numerical() const { return thrown && kind == turbolbm::ErrorKind::Numerical; }
    bool has(const std::string& text) const { return what.find(text) != std::string::npos; }
    bool starts(const std::string& text) const { return what.rfind(text, 0) == 0; }
};
template <class F>
Thrown ser_catch(F&& f) {
    Thrown t;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        t.thrown = true;
        t.kind = e.kind();
        t.what = e.what();
        INFO("message: " << t.what);
    }
    return t;
}

inline std::uint64_t ser_host_bytes() { return be::test_device().transfer_stats().to_host_bytes; }
inline std::uint64_t ser_device_bytes() { return be::test_device().transfer_stats().to_device_bytes; }

inline std::uint64_t ser_sample_bytes(std::size_t bodies) { return 224u * bodies; }

struct SerFix {
    m13::Row row;
    Geometry g;
    ForceSide side;
    explicit SerFix(bool ext = false) : row(make_row(ext)), g(box_geometry(row.lat, true)), side(make_config(row, ext)) {}
    static md::ModelConfig make_config(const m13::Row& r, bool ext) {
        md::ModelConfig cfg = force_config(r, "streaming.inplace");
        if (ext) {
            cfg.modules.push_back("observe.sums");
            cfg.modules.push_back("observe.health");
        }
        return cfg;
    }
    static m13::Row make_row(bool ext = false) {
        m13::Row r{m13::lat_spec("d2q9"), m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
        r.moving = true;
        r.local = ext;
        r.pressure = true;
        return r;
    }
    void fresh() {
        side.new_driver();
        side.load(g);
        side.drv->setup();
    }
    void computed() {
        side.drv.reset();
        side.drv = std::make_unique<sm::Driver>(be::test_device(), *side.built, turbolbm_m12b::computed_schedule(m13::modules(), *side.built), sm::DriverOptions{});
        side.load(g);
        side.drv->setup();
    }
    std::array<double, 3> centre() const { return {11.5, 9.5, 0.0}; }
};
inline SerFix& ser_fix() {
    static SerFix* f = new SerFix();
    return *f;
}
inline SerFix& ser_fix_ext() {
    static SerFix* f = new SerFix(true);
    return *f;
}

using SerReference = std::map<std::uint64_t, std::vector<ForceResults>>;
inline SerReference ser_reference(SerFix& f, const std::vector<std::vector<sm::ForceBody>>& lists, const std::vector<std::uint64_t>& times) {
    f.fresh();
    SerReference ref;
    for (const std::uint64_t T : times) {
        REQUIRE(T >= f.side.drv->step());
        if (T > f.side.drv->step()) f.side.drv->run(T - f.side.drv->step(), "lean");
        REQUIRE(f.side.drv->step() == T);
        std::vector<ForceResults> per_list;
        for (const std::vector<sm::ForceBody>& bodies : lists) per_list.push_back(f.side.drv->forces("f", bodies));
        ref[T] = std::move(per_list);
    }
    return ref;
}
inline std::vector<std::uint64_t> ser_times(std::uint64_t first, std::uint64_t every, std::uint64_t last) {
    std::vector<std::uint64_t> t;
    for (std::uint64_t T = first; T <= last; T += every) t.push_back(T);
    return t;
}
inline bool ser_matches(const ForceResults& got, const std::vector<std::uint64_t>& times, const SerReference& ref, std::size_t list) {
    std::size_t K = 0;
    if (!times.empty()) K = ref.at(times.front())[list].size();
    if (got.size() != times.size() * K) return false;
    for (std::size_t i = 0; i < times.size(); ++i) {
        const ForceResults& want = ref.at(times[i])[list];
        if (want.size() != K) return false;
        for (std::size_t j = 0; j < K; ++j)
            if (!ser_same(got[i * K + j], want[j])) return false;
    }
    return true;
}

inline void ser_plant(SerFix& f, float bad) {
    const Geometry& g = f.g;
    REQUIRE(f.side.drv->step() == 1);
    const std::vector<std::byte> raw = f.side.drv->read_field("f");
    std::size_t cell = 0;
    int dir = 0;
    for (std::size_t n = 0; n < g.cells() && dir == 0; ++n) {
        if (g.hs.kind[n] != m13::Kind::fluid) continue;
        for (int i = 1; i < g.hs.L->q; ++i) {
            const std::uint64_t nb = md::neighbour_index(g.hs.block, *g.hs.L, n, i);
            if (g.body[nb] == 1u && g.hs.wall_link(n, i)) {
                cell = n;
                dir = i;
                break;
            }
        }
    }
    REQUIRE(dir != 0);
    const std::uint64_t at = md::outgoing_address(g.hs.block, *g.hs.L, md::WallMode::one_step, cell, dir, 1u, true);
    REQUIRE(raw.size() == static_cast<std::size_t>(g.hs.L->q) * g.cells() * sizeof(float));
    std::vector<std::byte> corrupt = raw;
    std::memcpy(&corrupt[static_cast<std::size_t>(at) * sizeof(float)], &bad, sizeof(float));
    f.side.drv->write_field("f", corrupt);
}

inline std::pair<std::vector<std::uint64_t>, std::vector<std::byte>> ser_other_list(const Geometry& g) {
    const std::size_t E = g.body_cells().size();
    std::vector<std::uint64_t> cells;
    for (std::size_t n = g.cells(); n-- > 0 && cells.size() < E;)
        if (g.hs.kind[n] == m13::Kind::wall || g.hs.kind[n] == m13::Kind::moving_wall) cells.push_back(n);
    std::reverse(cells.begin(), cells.end());
    std::vector<std::uint32_t> ids(cells.size(), 1u);
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<std::uint32_t>(i % 2) + 1u;
    std::vector<std::byte> payload(ids.size() * 4);
    std::memcpy(payload.data(), ids.data(), payload.size());
    return {cells, payload};
}

inline bool ser_unusable(SerFix& f) {
    const Thrown a = ser_catch([&] { f.side.drv->run(1, "lean"); });
    const Thrown b = ser_catch([&] { (void)f.side.drv->forces("f", std::vector<sm::ForceBody>{ser_id(1)}); });
    return a.invalid() && b.invalid();
}

}
