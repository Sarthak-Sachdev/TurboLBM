#pragma once

#include <concepts>

#include "base/exact_sum.hpp"
#include "bodies/bodies_rig.hpp"

namespace turbolbm_m311a {

enum Kind : std::uint8_t { kFluid = 0, kMoving = 1, kPressure = 2, kWall = 3 };

struct Codes4 {
    std::array<std::uint32_t, 4> code{};
    std::uint32_t user_u1 = 0;
    std::size_t width = 4;
};
inline Codes4 codes4_of(const md::ModelRegistry& reg) {
    const md::BitGroup* kind = reg.celltypes.find("kind");
    REQUIRE(kind != nullptr);
    Codes4 c;
    c.code = {kind->code("fluid"), kind->code("moving_wall"), kind->code("pressure"), kind->code("wall")};
    const md::BitGroup* user = reg.celltypes.find("user");
    REQUIRE(user != nullptr);
    c.user_u1 = user->code("u1");
    c.width = md::elem_bytes(reg.celltypes.elem());
    return c;
}

struct World {
    m24::Case c;
    std::vector<std::uint8_t> kind;
    std::vector<std::uint32_t> id;
    World(const char* lattice, const U3& global) {
        c.lattice = lattice;
        c.global = global;
        c.periodic = {true, true, true};
        kind.assign(c.cells(), kFluid);
        id.assign(c.cells(), 0);
    }
    std::size_t at(std::uint32_t x, std::uint32_t y, std::uint32_t z = 0) const { return c.index(x, y, z); }
    void ball(std::uint32_t body, double cx, double cy, double cz, double r) {
        for (std::size_t n = 0; n < kind.size(); ++n) {
            const std::array<std::int64_t, 3> p = coords_of(c, n);
            const double ctr[3] = {cx, cy, cz};
            double d2 = 0.0;
            for (std::size_t a = 0; a < 3; ++a) {
                const double g = static_cast<double>(c.global[a]);
                double d = static_cast<double>(p[a]) - ctr[a];
                d -= g * std::round(d / g);
                d2 += d * d;
            }
            if (d2 > r * r) continue;
            REQUIRE((kind[n] == kFluid || (kind[n] == kMoving && id[n] == body)));
            kind[n] = kMoving;
            id[n] = body;
        }
    }
    void clear(std::uint32_t body) {
        for (std::size_t n = 0; n < kind.size(); ++n)
            if (kind[n] == kMoving && id[n] == body) {
                kind[n] = kFluid;
                id[n] = 0;
            }
    }
    void retarget(std::uint32_t body, double cx, double cy, double cz, double r) {
        clear(body);
        ball(body, cx, cy, cz, r);
    }
};

inline md::ModelConfig world_config(const World& w, const char* streaming, bool pressure, bool ids) {
    turbolbm_m13b::Row row{turbolbm_m13b::LatSpec{w.c.lattice, w.c.global}, turbolbm_m13b::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    row.moving = true;
    row.pressure = pressure;
    md::ModelConfig cfg = turbolbm_m13b::config_of(row, streaming);
    cfg.modules.push_back("body.moving");
    if (ids) {
        cfg.modules.push_back("observe.force");
        cfg.modules.push_back("observe.body_ids");
    }
    const bool d3 = turbolbm::lattice(w.c.lattice).dim == 3;
    cfg.params["body_force"] = md::ParamValue{{3e-6, -2e-6, d3 ? 1e-6 : 0.0}, false};
    return cfg;
}

inline std::vector<std::byte> world_words(const World& w, const Codes4& k) {
    std::vector<std::byte> out(w.kind.size() * k.width);
    for (std::size_t n = 0; n < w.kind.size(); ++n) {
        const std::uint32_t word = k.code[w.kind[n]];
        std::memcpy(&out[n * k.width], &word, k.width);
    }
    return out;
}

struct List {
    std::vector<std::uint64_t> cells;
    std::vector<std::uint32_t> ids;
    std::vector<std::byte> payload() const { return u32_bytes(ids); }
};
inline List body_cells_of(const World& w) {
    const turbolbm::Lattice& lat = turbolbm::lattice(w.c.lattice);
    List l;
    for (std::size_t n = 0; n < w.kind.size(); ++n) {
        if (w.kind[n] != kMoving) continue;
        for (int k = 1; k < lat.q; ++k)
            if (w.kind[neighbour_of(w.c, lat, n, k)] == kFluid) {
                l.cells.push_back(n);
                l.ids.push_back(w.id[n]);
                break;
            }
    }
    return l;
}
inline List body_id_of(const World& w) {
    List l;
    for (std::size_t n = 0; n < w.kind.size(); ++n)
        if (w.kind[n] == kMoving || w.kind[n] == kWall) {
            l.cells.push_back(n);
            l.ids.push_back(w.id[n]);
        }
    return l;
}
inline std::vector<std::uint64_t> outlet_of(const World& w) {
    const turbolbm::Lattice& lat = turbolbm::lattice(w.c.lattice);
    std::vector<std::uint64_t> l;
    for (std::size_t n = 0; n < w.kind.size(); ++n) {
        if (w.kind[n] != kFluid) continue;
        for (int k = 1; k < lat.q; ++k)
            if (w.kind[neighbour_of(w.c, lat, n, k)] == kPressure) {
                l.push_back(n);
                break;
            }
    }
    return l;
}

template <class D>
void load_world(D& d, const World& w, const Codes4& k, bool ids, const std::vector<float>* rho = nullptr, float rho_pressure = 1.002f) {
    d.write_field("celltype", world_words(w, k));
    std::vector<float> r(w.c.cells(), 1.0f);
    if (rho != nullptr) r = *rho;
    for (std::size_t n = 0; n < r.size(); ++n)
        if (w.kind[n] == kPressure) r[n] = rho_pressure;
    d.write_field("rho", turbolbm_m09b::bytes_of(r));
    d.write_field("u", turbolbm_m09b::bytes_of(std::vector<float>(static_cast<std::size_t>(w.c.dim()) * w.c.cells(), 0.0f)));
    const List bc = body_cells_of(w);
    d.set_sparse_list("body_cells", bc.cells, bc.payload());
    if (ids) {
        const List bi = body_id_of(w);
        d.set_sparse_list("body_id", bi.cells, bi.payload());
    }
}

inline Conversion convert_world(const World& a, const World& b, const Codes4& k) {
    const turbolbm::Lattice& lat = turbolbm::lattice(a.c.lattice);
    Conversion cv;
    for (std::size_t n = 0; n < a.kind.size(); ++n) {
        if (a.kind[n] == b.kind[n]) continue;
        cv.cells.push_back(n);
        cv.words.push_back(k.code[b.kind[n]]);
        if (b.kind[n] != kFluid) {
            ++cv.covered;
            continue;
        }
        cv.unc.push_back(cv.cells.size() - 1);
        std::vector<std::uint64_t> qn;
        for (int d = 1; d < lat.q; ++d) {
            const std::size_t m = neighbour_of(a.c, lat, n, d);
            if (a.kind[m] == kFluid && b.kind[m] == kFluid) qn.push_back(m);
        }
        if (qn.empty()) ++cv.empty_q;
        cv.q.push_back(std::move(qn));
    }
    return cv;
}

inline std::array<float, 3> wall_velocity_periodic(const F3& U, const F3& Om, const F3& R, std::int64_t xi, std::int64_t yi, std::uint32_t gx, std::uint32_t gy) {
    const float g[2] = {static_cast<float>(gx), static_cast<float>(gy)};
    const float p[2] = {static_cast<float>(xi), static_cast<float>(yi)};
    float r[2];
    for (int a = 0; a < 2; ++a) {
        const float Rw = R[static_cast<std::size_t>(a)] - g[a] * std::floor(R[static_cast<std::size_t>(a)] / g[a]);
        r[a] = p[a] - Rw;
        if (r[a] > g[a] / 2.0f) r[a] -= g[a];
        if (r[a] < -g[a] / 2.0f) r[a] += g[a];
    }
    return {U[0] - Om[2] * r[1], U[1] + Om[2] * r[0], 0.0f};
}

inline std::vector<std::uint32_t> u32s_of(const std::vector<std::byte>& b) {
    std::vector<std::uint32_t> v(b.size() / 4);
    if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * 4);
    return v;
}

inline std::vector<std::uint64_t> user_cells(sm::Driver& d, const std::string& field) {
    for (const sm::UserListState& u : d.raw_state().user_lists)
        if (u.field == field) return u.cells;
    return {};
}

inline std::size_t state_diff(const sm::RawState& a, const sm::RawState& b) {
    std::size_t d = a.step != b.step ? 1u : 0u;
    d += a.parity != b.parity ? 1u : 0u;
    if (a.fields.size() != b.fields.size()) return d + 1 + a.fields.size() + b.fields.size();
    for (std::size_t i = 0; i < a.fields.size(); ++i) d += (a.fields[i].first != b.fields[i].first || a.fields[i].second != b.fields[i].second) ? 1u : 0u;
    if (a.user_lists.size() != b.user_lists.size()) return d + 1;
    for (std::size_t i = 0; i < a.user_lists.size(); ++i) d += (a.user_lists[i].field != b.user_lists[i].field || a.user_lists[i].cells != b.user_lists[i].cells) ? 1u : 0u;
    return d;
}

inline double exact_mass(const std::vector<float>& out, const World& w, int q) {
    turbolbm::Fixed128 acc;
    const std::size_t N = w.c.cells();
    for (std::size_t n = 0; n < N; ++n) {
        if (w.kind[n] != kFluid) continue;
        float s = out[n];
        for (int k = 1; k < q; ++k) s += out[static_cast<std::size_t>(k) * N + n];
        acc.add(*turbolbm::to_fixed(static_cast<double>(s + 1.0f), 40));
    }
    return acc.to_double(40);
}
inline float density_of(const std::vector<float>& out, std::size_t N, int q, std::size_t n) {
    float s = out[n];
    for (int k = 1; k < q; ++k) s += out[static_cast<std::size_t>(k) * N + n];
    return s + 1.0f;
}

template <class G>
std::uint64_t empty_count(G& g) {
    if constexpr (requires { { g.empty_activation_count() } -> std::convertible_to<std::uint64_t>; }) {
        return g.empty_activation_count();
    } else {
        FAIL("BlockGroup::empty_activation_count() const is not declared");
        return 0;
    }
}

inline std::size_t views_diff_quiet(m24::Single& s, sm::BlockGroup& g) {
    const m24::Views a = m24::views_of(s), b = m24::views_of(g, true);
    return m24::count_diff(a.in, b.in) + m24::count_diff(a.out, b.out) + m24::count_diff(a.raw, b.raw);
}

inline std::unique_ptr<sm::BlockGroup> make_world_group(const World& w, const md::ModelConfig& cfg, const std::array<std::vector<std::uint32_t>, 3>& cuts) {
    m24::Case c = w.c;
    c.cuts = cuts;
    be::Device* dev = &be::test_device();
    sm::BlockGroupConfig bc;
    bc.model = cfg;
    bc.partition = c.partition(1, {});
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(&dev, 1), turbolbm_m13b::modules(), bc);
}

}
