#include "model/gen_exchange/exchange_plan.hpp"

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

std::uint64_t round16(std::uint64_t v) { return (v + 15) / 16 * 16; }

bool offset_exists(const BlockGeometry& g, const Offset& o) {
    bool any = false;
    for (int a = 0; a < 3; ++a) {
        if (o[a] == 0) continue;
        if (!g.split[a]) return false;
        any = true;
    }
    return any;
}

Box make_box(const BlockGeometry& g, const Offset& o, std::uint32_t w, bool receive) {
    const std::array<std::uint32_t, 3> pad = g.pad();
    Box b;
    for (int a = 0; a < 3; ++a) {
        const std::uint32_t n = g.owned[static_cast<std::size_t>(a)], p = pad[static_cast<std::size_t>(a)];
        const auto i = static_cast<std::size_t>(a);
        if (!g.split[i] || o[i] == 0) {
            b.lo[i] = p;
            b.ext[i] = n;
        } else if (o[i] > 0) {
            b.lo[i] = receive ? p + n : p + n - w;
            b.ext[i] = w;
        } else {
            b.lo[i] = receive ? p - w : p;
            b.ext[i] = w;
        }
    }
    return b;
}

const turbolbm::Lattice& lattice_of_q(std::uint32_t q) {
    for (const turbolbm::Lattice* l : turbolbm::all_lattices())
        if (static_cast<std::uint32_t>(l->q) == q) return *l;
    throw Error(ErrorKind::InvalidArgument, "message_layout: no lattice with " + std::to_string(q) + " directions");
}

}

int exchange_offset_code(const Offset& o) { return (o[0] + 1) + 3 * (o[1] + 1) + 9 * (o[2] + 1); }

std::uint64_t Box::cells() const { return static_cast<std::uint64_t>(ext[0]) * ext[1] * ext[2]; }

bool block_has_split(const BlockGeometry& g) { return g.split[0] || g.split[1] || g.split[2]; }

std::vector<Offset> block_offsets(const BlockGeometry& g) {
    std::vector<Offset> r;
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                const Offset o{x, y, z};
                if (offset_exists(g, o)) r.push_back(o);
            }
    return r;
}

bool shape_includes(HaloShape s, const Offset& o) {
    const int order = (o[0] != 0) + (o[1] != 0) + (o[2] != 0);
    if (order == 0) return false;
    switch (s) {
        case HaloShape::faces: return order == 1;
        case HaloShape::faces_edges: return order <= 2;
        case HaloShape::full: return true;
    }
    return false;
}

Box receive_box(const BlockGeometry& g, const Offset& o, std::uint32_t w) { return make_box(g, o, w, true); }
Box send_box(const BlockGeometry& g, const Offset& o, std::uint32_t w) { return make_box(g, o, w, false); }

std::vector<int> plus_pairs(const turbolbm::Lattice& lat, const Offset& o) {
    std::vector<int> r;
    for (int i = 1; i < lat.q; i += 2) {
        bool ok = true;
        for (int a = 0; a < 3; ++a)
            if (o[static_cast<std::size_t>(a)] != 0 && lat.c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)] != o[static_cast<std::size_t>(a)]) ok = false;
        if (ok) r.push_back(i);
    }
    return r;
}

void check_read_width(const BlockGeometry& g, const FieldSpec& f) {
    bool bad = f.halo_width > g.halo;
    for (std::size_t a = 0; a < 3; ++a)
        if (g.split[a] && f.halo_width > g.owned[a]) bad = true;
    if (bad)
        throw Error(ErrorKind::InvalidArgument, "DEV-15: halo width " + std::to_string(f.halo_width) + " of field '" + f.name + "' exceeds the block halo " + std::to_string(g.halo) +
                                                    " or the owned extent of a split axis");
}

MessageLayout message_layout(const ModelRegistry& reg, const ModelConfig& cfg, std::span<const std::string> names, const Offset& o) {
    MessageLayout m;
    for (const std::string& name : names) {
        const FieldSpec* f = reg.fields.find(name);
        if (f == nullptr || !block_has_split(cfg.block)) continue;
        if (f->halo == HaloMode::read || f->halo == HaloMode::sum) check_read_width(cfg.block, *f);
        if (f->halo == HaloMode::ddf && f->copies == 2)
            throw Error(ErrorKind::Configuration, "DEV-5: population set '" + name + "' uses streaming.two_array, which has no exchange on a block with a split axis");
    }
    if (!offset_exists(cfg.block, o)) return m;
    const Offset mo{-o[0], -o[1], -o[2]};
    std::uint64_t end = 0;
    for (const std::string& name : names) {
        const FieldSpec* f = reg.fields.find(name);
        if (f == nullptr) throw Error(ErrorKind::InvalidArgument, "message_layout: unknown field or set '" + name + "'");
        Section s;
        s.name = name;
        s.mode = f->halo;
        if (f->halo == HaloMode::ddf) {
            const turbolbm::Lattice& lat = lattice_of_q(f->components);
            s.entries = plus_pairs(lat, o).size() * receive_box(cfg.block, o, 1).cells() + plus_pairs(lat, mo).size() * send_box(cfg.block, o, 1).cells();
        } else if (f->halo == HaloMode::read) {
            if (!shape_includes(f->halo_shape, o)) continue;
            s.entries = static_cast<std::uint64_t>(f->components) * send_box(cfg.block, o, f->halo_width).cells();
        } else if (f->halo == HaloMode::sum) {
            if (!shape_includes(f->halo_shape, o)) continue;
            s.entries = static_cast<std::uint64_t>(f->components) * receive_box(cfg.block, o, f->halo_width).cells();
        } else {
            continue;
        }
        if (s.entries == 0) continue;
        s.bytes = s.entries * elem_bytes(f->elem);
        s.offset = round16(end);
        end = s.offset + s.bytes;
        m.sections.push_back(std::move(s));
    }
    m.bytes = round16(end);
    return m;
}

std::vector<std::string> exchange_kinds(const ModelRegistry& reg, const ModelConfig& cfg) {
    std::vector<std::string> kinds;
    if (!block_has_split(cfg.block)) return kinds;
    for (const FieldSpec& f : reg.fields.fields())
        if (f.halo == HaloMode::ddf && f.kind == FieldKind::ddf && f.copies == 1) kinds.push_back(f.name);
    for (const FieldSpec& f : reg.fields.fields())
        if (f.halo == HaloMode::read) kinds.push_back(f.name);
    return kinds;
}

std::uint64_t payload_bytes(const ModelRegistry& reg, const ModelConfig& cfg, std::string_view field, std::uint32_t width, HaloShape shape) {
    const FieldSpec* f = reg.fields.find(field);
    if (f == nullptr || f->halo != HaloMode::read) return 0;
    std::uint64_t bytes = 0;
    for (const Offset& o : block_offsets(cfg.block))
        if (shape_includes(shape, o)) bytes += static_cast<std::uint64_t>(f->components) * send_box(cfg.block, o, width).cells() * elem_bytes(f->elem);
    return bytes;
}

}
