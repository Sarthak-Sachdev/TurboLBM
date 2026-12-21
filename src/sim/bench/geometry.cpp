#include <algorithm>
#include <cmath>
#include <cstring>

#include "base/error.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/bench/m114_internal.hpp"

namespace turbolbm::sim::bench::detail {

namespace {

constexpr float kLidSpeed = 0.05f;
constexpr float kPressureDelta = 0.0005f;

std::array<std::uint32_t, 3> coords_of(std::uint64_t n, const std::array<std::uint32_t, 3>& box) {
    return {static_cast<std::uint32_t>(n % box[0]), static_cast<std::uint32_t>((n / box[0]) % box[1]), static_cast<std::uint32_t>(n / (static_cast<std::uint64_t>(box[0]) * box[1]))};
}

}

std::uint32_t kind_code(const BuiltModel& m, const char* name) { return m.registry.celltypes.find("kind")->code(name); }

GeometryState make_geometry_state(const BuiltModel& built, const RunExtras& e, std::array<std::uint32_t, 3> box, std::string_view walls) {
    GeometryState g;
    g.box = box;
    const std::uint64_t cells = g.cells();
    g.rho.assign(static_cast<std::size_t>(cells), 1.0f);
    if (walls != "none") {
        auto [flags, count] = wall_flags(walls, box);
        g.wall_cells = count;
        g.words.assign(static_cast<std::size_t>(cells), 0u);
        const std::uint32_t wall = kind_code(built, "wall");
        for (std::size_t n = 0; n < flags.size(); ++n)
            if (flags[n] != 0) g.words[n] = wall;
    }
    const std::string& kind = e.geometry.kind;
    if (kind == "plain") return g;
    if (g.words.empty()) g.words.assign(static_cast<std::size_t>(cells), 0u);
    const int dim = turbolbm::lattice(e.lattice).dim;
    const std::size_t axis = dim == 2 ? 1u : 2u;
    auto ensure_u = [&] {
        if (g.u.empty()) g.u.assign(static_cast<std::size_t>(dim * cells), 0.0f);
    };
    if (kind == "lid") {
        ensure_u();
        const std::uint32_t code = kind_code(built, "moving_wall");
        for (std::uint64_t n = 0; n < cells; ++n)
            if (coords_of(n, box)[axis] == box[axis] - 1) {
                g.words[static_cast<std::size_t>(n)] = code;
                g.u[static_cast<std::size_t>(n)] = kLidSpeed;
            }
    } else if (kind == "pressure2") {
        if (box[0] < 3) throw Error(ErrorKind::InvalidArgument, "--geometry pressure2 needs at least 3 cells along x");
        const std::uint32_t code = kind_code(built, "pressure");
        for (std::uint64_t n = 0; n < cells; ++n) {
            const std::uint32_t x = coords_of(n, box)[0];
            if (x != 0 && x != box[0] - 1) continue;
            g.words[static_cast<std::size_t>(n)] = code;
            g.rho[static_cast<std::size_t>(n)] = x == 0 ? 1.0f + kPressureDelta : 1.0f - kPressureDelta;
        }
    } else if (kind == "eq_inlet") {
        ensure_u();
        const std::uint32_t code = kind_code(built, "equilibrium");
        for (std::uint64_t n = 0; n < cells; ++n)
            if (coords_of(n, box)[0] == 0) {
                g.words[static_cast<std::size_t>(n)] = code;
                g.u[static_cast<std::size_t>(n)] = kLidSpeed;
            }
    } else {
        const std::uint32_t code = kind_code(built, "wall");
        const std::uint32_t K = e.geometry.bodies;
        const bool by_id = e.body_select == "id";
        if (!by_id && K > 3) throw Error(ErrorKind::InvalidArgument, "--geometry " + geometry_text(e.geometry) + ": bodies by user group are at most 3 (u1 to u3); use --body-select id");
        const model::BitGroup* user = built.registry.celltypes.find("user");
        const double R = static_cast<double>(e.geometry.radius);
        std::vector<std::uint32_t> id(static_cast<std::size_t>(cells), 0u);
        for (std::uint32_t b = 0; b < K; ++b) {
            const std::array<double, 3> c = {box[0] * (b + 0.5) / K - 0.5, 0.5 * (box[1] - 1), 0.5 * (box[2] - 1)};
            for (std::uint64_t n = 0; n < cells; ++n) {
                const std::array<std::uint32_t, 3> p = coords_of(n, box);
                const double dx = p[0] - c[0], dy = p[1] - c[1], dz = dim == 3 ? p[2] - c[2] : 0.0;
                if (dx * dx + dy * dy + dz * dz <= R * R && id[static_cast<std::size_t>(n)] == 0) id[static_cast<std::size_t>(n)] = b + 1;
            }
        }
        for (std::uint64_t n = 0; n < cells; ++n)
            if (id[static_cast<std::size_t>(n)] != 0) {
                g.words[static_cast<std::size_t>(n)] = code;
                if (by_id) {
                    g.body_cells.push_back(n);
                    g.body_ids.push_back(id[static_cast<std::size_t>(n)]);
                } else {
                    g.words[static_cast<std::size_t>(n)] |= user->code("u" + std::to_string(id[static_cast<std::size_t>(n)]));
                }
            }
        if (std::none_of(id.begin(), id.end(), [](std::uint32_t v) { return v != 0; })) throw Error(ErrorKind::InvalidArgument, "--geometry " + kind + ": no cell inside the box");
        g.wall_cells = static_cast<std::uint64_t>(std::count_if(g.words.begin(), g.words.end(), [](std::uint32_t w) { return w != 0; }));
    }
    return g;
}

void load_geometry(Driver& drv, const BuiltModel& built, const GeometryState& g) {
    if (!g.words.empty()) {
        const std::size_t w = model::elem_bytes(built.registry.celltypes.elem());
        std::vector<std::byte> ct(g.words.size() * w, std::byte{0});
        for (std::size_t n = 0; n < g.words.size(); ++n)
            if (g.words[n] != 0) std::memcpy(&ct[n * w], &g.words[n], w);
        drv.write_field("celltype", ct);
    }
    drv.write_field("rho", std::as_bytes(std::span<const float>(g.rho)));
    if (!g.u.empty()) drv.write_field("u", std::as_bytes(std::span<const float>(g.u)));
    if (!g.body_cells.empty()) {
        std::vector<std::byte> payload(g.body_ids.size() * sizeof(std::uint32_t));
        std::memcpy(payload.data(), g.body_ids.data(), payload.size());
        drv.set_sparse_list("body_id", g.body_cells, payload);
    }
}

std::vector<ForceBody> geometry_bodies(const Geometry& g, const std::string& select, std::array<std::uint32_t, 3> box) {
    std::vector<ForceBody> v;
    for (std::uint32_t b = 1; b <= g.bodies; ++b) {
        ForceBody body;
        (select == "id" ? body.id : body.user) = b;
        if (select != "id") body.R = std::array<double, 3>{box[0] * (b - 0.5) / g.bodies - 0.5, 0.5 * (box[1] - 1), 0.5 * (box[2] - 1)};
        v.push_back(body);
    }
    return v;
}

std::size_t add_series(Driver& drv, const RunExtras& e, std::array<std::uint32_t, 3> box) {
    ForceSeries s;
    s.set = "f";
    s.bodies = geometry_bodies(e.geometry, e.body_select, box);
    s.start = 0;
    s.every = e.series->first;
    s.flush = e.series->second;
    return drv.add_force_series(std::move(s));
}

}
