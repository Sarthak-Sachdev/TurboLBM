#include <algorithm>
#include <cctype>

#include "base/error.hpp"
#include "model/gen_particles/capacity.hpp"
#include "model/free_surface/refusals.hpp"
#include "model/gen_particles/refusals.hpp"
#include "model/lattice/lattice.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm::model {

namespace {

[[noreturn]] void manifest_error(const Module& m, const SrcPos& pos, const std::string& detail) {
    throw AssemblyError(ErrorCode::E_MANIFEST, "ARCH-10", m.name, pos, detail);
}

bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

void add_condition(std::vector<CellCondition>& v, const CellCondition& c) {
    const auto same = [&](const CellCondition& x) { return x.group == c.group && x.value == c.value; };
    if (std::none_of(v.begin(), v.end(), same)) v.push_back(c);
}

HaloShape lattice_halo_shape(const turbolbm::Lattice& lat) {
    int reach = 0;
    for (const auto& c : lat.c) reach = std::max(reach, (c[0] != 0) + (c[1] != 0) + (c[2] != 0));
    if (reach >= lat.dim) return HaloShape::full;
    return reach == 2 ? HaloShape::faces_edges : HaloShape::faces;
}

bool names_word(const std::string& text, const std::string& word) {
    const auto ident = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; };
    for (std::size_t p = text.find(word); p != std::string::npos; p = text.find(word, p + 1))
        if ((p == 0 || (!ident(text[p - 1]) && text[p - 1] != ':')) && (p + word.size() >= text.size() || !ident(text[p + word.size()]))) return true;
    return false;
}

}

namespace {

Elem lagrangian_elem(const std::string& type) {
    if (type == "i32") return Elem::i32;
    if (type == "u32") return Elem::u32;
    if (type == "u64") return Elem::u64;
    if (type == "u8") return Elem::u8;
    return Elem::f32;
}

std::uint64_t declared_capacity(const Module& m, const LagrangianDecl& l, const ModelConfig& cfg) {
    double v = 0.0;
    const auto it = cfg.params.find(l.capacity_param);
    if (it != cfg.params.end() && !it->second.v.empty()) v = it->second.v[0];
    else
        for (const ParamDecl& p : m.params)
            if (p.name == l.capacity_param && !p.def.empty()) v = p.def[0];
    if (!(v > 0.0))
        throw Error(ErrorKind::Configuration, "EXT-44: the capacity of the particle set '" + l.name + "' is 0: the caller (driver or front end) must give the parameter '" + l.capacity_param +
                                                  "' the default max(1024, ceil(1.5 N0 / blocks)) of lagrangian_capacity once N0 is known");
    return lagrangian_capacity(static_cast<std::uint64_t>(v), 0, 1);
}

std::uint32_t particle_reach(const ActiveSet& active, const ModelConfig& cfg) {
    bool particles = false;
    for (const Module* m : active.modules) particles = particles || !m->lagrangian.empty();
    if (!particles) return 0;
    const auto it = cfg.params.find("kernel");
    const double kernel = it != cfg.params.end() && !it->second.v.empty() ? it->second.v[0] : 0.0;
    return kernel < 0.5 ? 1u : 2u;
}

std::uint32_t g_test_u_halo_width = 0;

}

void set_test_u_halo_width(std::uint32_t width) { g_test_u_halo_width = width; }

ModelRegistry build_registry(const ActiveSet& active, const ModelConfig& cfg) {
    check_particle_refusals(active, cfg);
    check_free_surface_refusals(active, cfg);
    const std::uint32_t reach = particle_reach(active, cfg);
    std::vector<BitGroupRequest> requests;
    std::vector<CellCondition> wall_like, skipped;
    for (const Module* m : active.modules) {
        for (const BitGroupDecl& g : m->celltypes) {
            const std::string where = "cell-type group '" + g.name + "': ";
            for (const std::string& v : g.wall_like) {
                if (!has(g.values, v)) manifest_error(*m, g.pos, where + "wall_like entry '" + v + "' is not a value");
                if (!has(g.not_updated, v)) manifest_error(*m, g.pos, where + "wall_like value '" + v + "' is missing from not_updated");
            }
            for (const std::string& v : g.not_updated)
                if (!has(g.values, v)) manifest_error(*m, g.pos, where + "not_updated entry '" + v + "' is not a value");
            if (g.rule && (names_word(g.rule->cls, g.name) || names_word(g.rule->near, g.name)))
                manifest_error(*m, g.rule->pos, where + "the rule names the group's own tag");
            for (const std::string& v : g.wall_like) add_condition(wall_like, {g.name, v});
            for (const std::string& v : g.not_updated) add_condition(skipped, {g.name, v});
            requests.push_back(BitGroupRequest{g.name, g.width, g.values, g.wall_like, g.not_updated, m->name});
        }
    }
    requests.push_back(BitGroupRequest{"user", 2, {"u0", "u1", "u2", "u3"}, {}, {}, "framework"});
    if (cfg.block.split[2])
        for (const Module* m : active.modules)
            for (const SetDecl& s : m->sets)
                if (turbolbm::lattice(s.lattice).dim == 2)
                    throw Error(ErrorKind::Configuration, "MEM-22: a block of the two-dimensional lattice '" + s.lattice + "' (set '" + s.name + "') cannot be split along axis z");

    CelltypeLayout layout = CelltypeLayout::allocate(requests);
    FieldRegistry fields(cfg.block);
    FieldSpec celltype{"celltype", layout.elem(), FieldKind::scalar, 1, 1, "framework"};
    celltype.halo = HaloMode::read;
    celltype.halo_width = std::max<std::uint32_t>(1, reach);
    for (const Module* m : active.modules)
        for (const SetDecl& s : m->sets) celltype.halo_shape = std::max(celltype.halo_shape, lattice_halo_shape(turbolbm::lattice(s.lattice)));
    if (reach > 0) celltype.halo_shape = HaloShape::full;
    fields.add(std::move(celltype));

    std::vector<SetKinds> kinds;
    for (const Module* m : active.modules) {
        for (const SetDecl& s : m->sets) {
            const turbolbm::Lattice& lat = turbolbm::lattice(s.lattice);
            const auto st = cfg.storage.find(s.name);
            const Elem elem = st != cfg.storage.end() ? st->second : s.elem;
            std::string generator;
            const auto gen = cfg.streaming.find(s.name);
            if (gen != cfg.streaming.end()) {
                generator = gen->second;
            } else {
                for (const Module* p : active.modules)
                    if (p->generator && has(p->provides, "store:" + s.name)) { generator = *p->generator; break; }
            }
            const std::uint32_t copies = generator == "streaming.two_array" ? 2 : 1;
            FieldSpec pop{s.name, elem, FieldKind::ddf, static_cast<std::uint32_t>(lat.q), copies, m->name};
            pop.halo = HaloMode::ddf;
            fields.add(std::move(pop));
            if (active.provides("velocity:" + s.name)) {
                FieldSpec rho{"rho", Elem::f32, FieldKind::scalar, 1, 1, m->name};
                FieldSpec u{"u", Elem::f32, FieldKind::vector, static_cast<std::uint32_t>(lat.dim), 1, m->name};
                rho.persistence = u.persistence = Persistence::derived;
                rho.halo = u.halo = HaloMode::read;
                rho.halo_shape = u.halo_shape = lattice_halo_shape(lat);
                if (reach > 0) {
                    u.halo_width = g_test_u_halo_width != 0 ? g_test_u_halo_width : reach;
                    u.halo_shape = HaloShape::full;
                }
                fields.add(std::move(rho));
                fields.add(std::move(u));
            }
            kinds.push_back(SetKinds{s.name, wall_like, skipped});
        }
    }
    for (const Module* m : active.modules)
        for (const FieldDecl& f : m->fields) {
            std::uint32_t comps = f.components;
            if (f.kind == FieldKind::ddf && !f.kind_arg.empty()) comps = static_cast<std::uint32_t>(turbolbm::lattice(f.kind_arg).q);
            if (f.per_direction)
                for (const Module* h : active.modules)
                    for (const SetDecl& s : h->sets)
                        if (s.name == "f") comps = std::max(comps, static_cast<std::uint32_t>(turbolbm::lattice(s.lattice).q));
            FieldSpec spec{f.name, f.element, f.kind, comps, 1, m->name};
            spec.mirror = f.mirror;
            spec.halo = f.halo;
            spec.halo_width = f.halo_width;
            spec.halo_shape = f.halo_shape;
            if (f.name == "force_spread" && spreading_fast(active, cfg)) {
                spec.halo = HaloMode::sum;
                spec.halo_width = reach;
                spec.halo_shape = HaloShape::full;
            }
            spec.persistence = f.persistence;
            spec.entries = f.entries;
            spec.initial = f.initial;
            fields.add(std::move(spec));
        }
    for (const Module* m : active.modules)
        for (const LagrangianDecl& l : m->lagrangian) {
            const std::uint64_t capacity = declared_capacity(*m, l, cfg);
            for (const LagrangianDecl::Attr& a : l.attributes) {
                FieldSpec spec{l.name + ":" + a.name, lagrangian_elem(a.type), FieldKind::lagrangian, a.components, 1, m->name};
                spec.persistence = l.persistence;
                spec.capacity = capacity;
                fields.add(std::move(spec));
            }
        }
    if (!cfg.component_halos.empty()) {
        FieldRegistry raised(cfg.block);
        std::vector<RaisedHalo> declared;
        for (const HaloRequest& r : cfg.component_halos) {
            const FieldSpec* f = fields.find(r.field);
            if (f == nullptr) throw Error(ErrorKind::Configuration, "GFX-26: the halo request names the field '" + r.field + "', which does not exist");
            if (f->halo != HaloMode::read) throw Error(ErrorKind::Configuration, "GFX-26: the halo request names the field '" + r.field + "', whose halo mode is not read; DEV-15 permits the cell-type field and an isosurface scalar only");
            if (r.width > 2) throw Error(ErrorKind::Configuration, "GFX-26: the halo request for '" + r.field + "' has width " + std::to_string(r.width) + ", above 2 (DEV-15)");
            if (f->persistence == Persistence::derived) throw Error(ErrorKind::Configuration, "GFX-26: the halo request names the derived field '" + r.field + "'; a component reads derived fields at the step boundary without a halo (ARCH-19)");
        }
        for (FieldSpec f : fields.fields()) {
            const std::uint32_t w0 = f.halo_width;
            const HaloShape s0 = f.halo_shape;
            for (const HaloRequest& r : cfg.component_halos)
                if (r.field == f.name) {
                    f.halo_width = std::max(f.halo_width, r.width);
                    f.halo_shape = std::max(f.halo_shape, r.shape);
                }
            if (f.halo_width != w0 || f.halo_shape != s0) declared.push_back({f.name, w0, s0});
            raised.add(std::move(f));
        }
        fields = std::move(raised);
        return ModelRegistry{std::move(layout), std::move(fields), std::move(kinds), std::move(declared)};
    }
    return ModelRegistry{std::move(layout), std::move(fields), std::move(kinds), {}};
}

std::vector<std::string> core_input_classes(const ActiveSet& active, std::string_view field) {
    if (field != "rho" && field != "u") return {};
    const bool open = std::any_of(active.modules.begin(), active.modules.end(), [](const Module* m) { return m->name == "boundary.open"; });
    const bool wet = std::any_of(active.modules.begin(), active.modules.end(), [](const Module* m) { return m->name == "boundary.wet_face"; });
    std::vector<std::string> out;
    if (open) out.push_back("open");
    if (wet)
        for (const char* v : {"wet_face:velocity", "wet_face:pressure", "wet_face:slip"}) out.push_back(v);
    return out;
}

}
