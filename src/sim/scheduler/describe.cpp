#include "sim/scheduler/describe.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include <vector>

#include "model/gen_exchange/exchange_plan.hpp"
#include "model/registry/sparse.hpp"

namespace turbolbm::sim {

namespace {

std::string join(const std::vector<std::string>& v, const char* sep = ", ") {
    if (v.empty()) return "none";
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) s += (i != 0 ? sep : "") + v[i];
    return s;
}

const char* flavour_text(model::Flavour f) { return f == model::Flavour::lean ? "lean" : (f == model::Flavour::writing ? "writing" : "moments-only"); }

const char* elem_text(model::Elem e) {
    switch (e) {
        case model::Elem::u8: return "u8";
        case model::Elem::u16: return "u16";
        default: return "u32";
    }
}

std::string record_line(const ScheduledPass& p) {
    std::string tail;
    for (const ParityRef& r : p.parity) tail += ", parity " + r.set + "+" + std::to_string(static_cast<int>(r.shift));
    if (p.role == PassRole::exchange) {
        std::vector<std::string> parts;
        for (const ExchangePart& e : p.exchange) {
            const char* mode = e.mode == model::HaloMode::ddf ? "ddf" : (e.mode == model::HaloMode::sum ? "sum" : "read");
            parts.push_back(e.field + (e.part.empty() ? "" : ":" + e.part) + " (" + mode + ")");
        }
        return "  exchange: " + join(parts) + tail + "\n";
    }
    const std::string head = p.role == PassRole::fused ? "  fused " + p.name + " (" + flavour_text(p.flavour) + "): " : "  pass " + p.name + ": ";
    return head + "kernel " + p.kernel + ", domain " + p.domain + ", reads " + join(p.reads) + ", writes " + join(p.writes) + tail + "\n";
}

std::string records(const std::vector<ScheduledPass>& v) {
    std::string s;
    for (const ScheduledPass& p : v) s += record_line(p);
    return s;
}

std::uint64_t list_traffic(const std::vector<std::string>& names, const model::ModelRegistry& reg) {
    std::vector<std::string> seen;
    std::uint64_t bytes = 0;
    for (const std::string& text : names) {
        const std::string name = text.substr(0, text.find(':'));
        if (std::find(seen.begin(), seen.end(), name) != seen.end()) continue;
        seen.push_back(name);
        if (const model::FieldSpec* f = reg.fields.find(name); f != nullptr && f->kind != model::FieldKind::sparse) bytes += static_cast<std::uint64_t>(model::elem_bytes(f->elem)) * f->components;
    }
    return bytes;
}

const char* shape_text(model::HaloShape s) { return s == model::HaloShape::faces ? "faces" : (s == model::HaloShape::faces_edges ? "faces+edges" : "full"); }

}

std::uint64_t traffic_bytes_per_cell(const ScheduledPass& p, const model::ModelRegistry& reg) {
    if (p.role == PassRole::exchange) return 0;
    return list_traffic(p.reads, reg) + list_traffic(p.writes, reg);
}

std::string describe(const Schedule& s, const model::ModelRegistry& reg, const model::ModelConfig& cfg, const DescribeContext& ctx) {
    const model::BlockGeometry& b = reg.fields.block();
    const std::array<std::uint32_t, 3> pad = b.padded();
    const std::uint64_t cells = static_cast<std::uint64_t>(b.owned[0]) * b.owned[1] * b.owned[2];
    std::string o = "turbolbm schedule\n";

    o += "model: " + join(cfg.modules) + "; wall mode " + (cfg.wall == model::WallMode::one_step ? "one_step" : "implicit") + "; f16s accessor " +
         (cfg.f16s == model::F16sVariant::hardware ? "hardware" : "software") + "\n";

    bool any_halo = false;
    model::HaloShape shape = model::HaloShape::faces;
    for (const model::FieldSpec& f : reg.fields.fields()) {
        if (f.halo == model::HaloMode::none) continue;
        any_halo = true;
        shape = std::max(shape, f.halo_shape);
    }
    const auto dims = [](const std::array<std::uint32_t, 3>& a) { return std::to_string(a[0]) + "x" + std::to_string(a[1]) + "x" + std::to_string(a[2]); };
    o += "block: owned " + dims(b.owned) + ", padded " + dims(pad) + ", halo " + std::to_string(b.halo) + " (" +
         (b.halo == 0 || !any_halo ? "none" : shape_text(shape)) + "), index " + (b.index64() ? "64" : "32") + "-bit, launch " +
         (cfg.shape == model::LaunchShape::linear ? "linear" : "grid3d") + ", work group " + std::to_string(ctx.work_group) + "\n";
    if (const model::FieldSpec* fs = reg.fields.find("force_spread"); fs != nullptr && fs->halo == model::HaloMode::sum)
        o += "spreading: fast (EXT-33): FP32 atomic additions, force_spread and every field it drives are not bit-reproducible from run to run or across partitions; excluded from the bit-identical partition and restart tests\n";

    for (const model::RaisedHalo& d : reg.raised) {
        const model::FieldSpec* f = reg.fields.find(d.field);
        if (f == nullptr || !model::block_has_split(b)) continue;
        o += "halo: " + f->name + " halo width " + std::to_string(f->halo_width) + " " + shape_text(f->halo_shape) + " (raised by graphics, GFX-26; payload per exchange " +
             std::to_string(model::payload_bytes(reg, cfg, f->name, d.width, d.shape)) + " bytes at width " + std::to_string(d.width) + ", " +
             std::to_string(model::payload_bytes(reg, cfg, f->name, f->halo_width, f->halo_shape)) + " bytes at width " + std::to_string(f->halo_width) + ")\n";
    }

    std::vector<std::string> groups;
    for (const model::BitGroup& g : reg.celltypes.groups())
        groups.push_back(g.name + " " + std::to_string(g.offset) + (g.width > 1 ? "-" + std::to_string(g.offset + g.width - 1) : ""));
    o += std::string("cell types: ") + elem_text(reg.celltypes.elem()) + ", " + std::to_string(reg.celltypes.bits_used()) + " bits: " + join(groups) + "\n";

    const model::MemoryReport mem = reg.fields.report(reg.celltypes);
    std::vector<std::string> rows;
    for (const model::FieldRow& r : mem.rows) rows.push_back(r.name + " " + std::to_string(r.bytes_per_cell));
    o += "fields: " + join(rows) + "; total " + std::to_string(mem.bytes_per_cell) + " bytes per cell\n";

    for (const model::FieldSpec& f : reg.fields.fields()) {
        if (f.kind != model::FieldKind::sparse) continue;
        const auto built = std::find_if(ctx.sparse.begin(), ctx.sparse.end(), [&](const SparseBuilt& s) { return s.field == f.name; });
        if (built == ctx.sparse.end()) {
            o += "sparse: " + f.name + " not built\n";
            continue;
        }
        const model::SparseBytes sb = model::sparse_bytes(built->entries, f.components, f.elem, b.index64());
        char share[32];
        std::snprintf(share, sizeof share, "%.2f", cells == 0 ? 0.0 : 100.0 * static_cast<double>(built->entries) / static_cast<double>(cells));
        o += "sparse: " + f.name + " " + std::to_string(built->entries) + " entries, " + std::to_string(sb.payload + sb.list + sb.table) + " bytes (payload " + std::to_string(sb.payload) +
             ", list " + std::to_string(sb.list) + ", table " + std::to_string(sb.table) + "), lookups " + share + " % of cells\n";
    }

    if (!ctx.reductions.empty()) o += ctx.reductions + "\n";

    std::vector<std::string> sets;
    for (const SetParity& p : s.sets) sets.push_back(p.set + " phase " + std::to_string(static_cast<int>(p.phase)));
    o += "parity: " + join(sets) + "\n";

    o += "finalisation:\n" + records(s.setup);
    for (const StepClass& c : s.steps) {
        std::uint64_t per_cell = 0;
        for (const ScheduledPass& p : c.passes) per_cell += traffic_bytes_per_cell(p, reg);
        o += "step class " + c.name + " (flavour " + flavour_text(c.flavour) + "): " + std::to_string(per_cell) + " bytes per cell, " + std::to_string(per_cell * cells) +
             " bytes per step\n" + records(c.passes);
    }
    o += "writing pinned by: " + join(s.pins) + "\n";

    if (std::find(cfg.modules.begin(), cfg.modules.end(), "boundary.open") != cfg.modules.end()) {
        const model::FieldSpec* pops = nullptr;
        for (const model::FieldSpec& f : reg.fields.fields())
            if (f.kind == model::FieldKind::ddf && pops == nullptr) pops = &f;
        const std::uint64_t q = pops != nullptr ? pops->components : 0, sb = pops != nullptr ? model::elem_bytes(pops->elem) : 4;
        const std::uint64_t dim = reg.fields.find("u") != nullptr ? reg.fields.find("u")->components : 3, ct = model::elem_bytes(reg.celltypes.elem());
        const std::uint64_t state = 4 * (1 + dim);
        if (!s.steps.empty()) {
            const std::vector<ScheduledPass>& seq = s.steps.front().passes;
            const auto is_open = [](const ScheduledPass& p) { return p.role == PassRole::pass && (p.kernel.rfind("mp_boundary_open_", 0) == 0 || p.name == "open_target" || p.name == "open_rebuild"); };
            const auto has = [](const std::vector<std::string>& v, const char* t) { return std::find(v.begin(), v.end(), t) != v.end(); };
            for (std::size_t i = 0; i < seq.size(); ++i) {
                const ScheduledPass& p = seq[i];
                if (!is_open(p)) continue;
                std::string after = "the start of the step";
                for (std::size_t k = i; k-- > 0;)
                    if (seq[k].role != PassRole::exchange) {
                        after = seq[k].role == PassRole::fused ? "fused" : seq[k].name;
                        break;
                    }
                std::string par;
                for (const ParityRef& r : p.parity) par += ", parity " + r.set + "+" + std::to_string(static_cast<int>(r.shift));
                const std::uint64_t loads = (has(p.reads, "f:outgoing") ? 2 : 0) + (has(p.reads, "f:incoming") ? 2 : 0), stores = has(p.writes, "f:incoming") ? 1 : 0;
                const bool writes_state = has(p.writes, "rho") && has(p.writes, "u");
                const std::uint64_t state_reads = writes_state ? 1 : 5, state_writes = writes_state ? 1 : 0;
                o += "boundary.open: pass " + p.name + " after " + after + ", domain " + p.domain + par + ": reads " + join(p.reads) + "; writes " + join(p.writes) +
                     "; the reads of rho and u at open cells are not declared (recorded deviation S2, ordering by after); upper bound " +
                     std::to_string((loads + stores) * q * sb + (state_reads + state_writes) * state + ct) + " B per open cell (face cell, 2 loads per declared view; an edge or corner cell loads 2 per open face in open_target and none in open_rebuild; derived from the declared population access, not measured)\n";
            }
        }
        o += "boundary.open: fused fragment open_moments (stage moments): open cells take rho, u from the fields and prescribe them (the field write skips them)\n";
    }

    if (std::find(cfg.modules.begin(), cfg.modules.end(), "subgrid.wale") != cfg.modules.end()) {
        const auto cw = cfg.params.find("wale_cw");
        char cws[32];
        std::snprintf(cws, sizeof cws, "%g", cw != cfg.params.end() && !cw->second.v.empty() ? cw->second.v.front() : 0.5);
        o += std::string("subgrid.wale: WALE eddy viscosity (Nicoud and Ducros 1999), C_w ") + cws + ", filter width 1 cell, tau = tau0 + 3 nu_t (WALE-2, WALE-7)\n";
        o += "subgrid.wale: gradient by finite differences of the velocity of the previous step (one-step lag, WALE-8); walls at half a cell, pressure cells and open-face normals one-sided\n";
        if (!s.steps.empty()) {
            const std::vector<ScheduledPass>& seq = s.steps.front().passes;
            for (std::size_t i = 0; i < seq.size(); ++i) {
                const ScheduledPass& p = seq[i];
                if (p.role != PassRole::pass || p.name != "wale_nu") continue;
                std::string after = "the start of the step";
                for (std::size_t k = i; k-- > 0;)
                    if (seq[k].role != PassRole::exchange) {
                        after = seq[k].role == PassRole::fused ? "fused" : seq[k].name;
                        break;
                    }
                const bool pins = std::find(s.pins.begin(), s.pins.end(), p.name) != s.pins.end();
                o += "subgrid.wale: pass " + p.name + " after " + after + ", domain " + p.domain + ": reads " + join(p.reads) + " (u and celltype at the cell and at +-1, +-2 along each axis); writes " + join(p.writes) +
                     (pins ? "; pins the writing flavour" : "") + "; " + std::to_string(traffic_bytes_per_cell(p, reg)) + " B per cell and step (declared fields at the own cell, derived from the declaration)\n";
            }
        }
        o += "subgrid.wale: fused fragment wale_relax (stage relaxation): omega = omega0 / (1 + 3 omega0 nu_t) from wale_nu_t of the own cell\n";
        if (const model::FieldSpec* f = reg.fields.find("wale_nu_t"))
            o += "subgrid.wale: state wale_nu_t, " + std::to_string(static_cast<std::uint64_t>(model::elem_bytes(f->elem)) * f->components) + " B per cell, " +
                 (f->persistence == model::Persistence::checkpointed ? "checkpointed" : (f->persistence == model::Persistence::derived ? "derived" : "scratch")) + "\n";
        o += "subgrid.wale: nu_t samples of step t show the eddy viscosity computed from the velocity of step t-1 (WALE-8, WALE-10)\n";
    }

    {
        const bool hrr = std::find(cfg.modules.begin(), cfg.modules.end(), "collision.hrr") != cfg.modules.end();
        const bool rr = std::find(cfg.modules.begin(), cfg.modules.end(), "collision.rr") != cfg.modules.end();
        if (hrr || rr) {
            const std::string mod = hrr ? "collision.hrr" : "collision.rr";
            const bool d2 = std::find(cfg.modules.begin(), cfg.modules.end(), "lattice.d2q9") != cfg.modules.end();
            const std::string terms = d2 ? "D2Q9 third-order terms xxy, xyy" : "D3Q19 third-order set of [JMS eqs. (21)-(26)]";
            double sigma = 1.0;
            if (hrr) {
                const auto sg = cfg.params.find("reg_sigma");
                sigma = sg != cfg.params.end() && !sg->second.v.empty() ? sg->second.v.front() : 0.9;
                if (ctx.reg_sigma) sigma = *ctx.reg_sigma;
            }
            char sgs[32];
            std::snprintf(sgs, sizeof sgs, "%g", sigma);
            o += mod + ": " + (hrr ? "hybrid" : "local") + " recursive regularised BGK, " + terms + ", equilibrium second order (CORE-4)";
            if (hrr) o += std::string(", sigma ") + sgs + " (run parameter reg_sigma)";
            o += "\n";
            if (hrr) {
                char hv[32];
                std::snprintf(hv, sizeof hv, "%.1e", 0.0204 * (1.0 - sigma) / sigma);
                o += mod + ": strain of the velocity of the previous step (one-step lag), tau = 1 / omega in the finite-difference term; walls at half a cell, pressure cells and open-face normals one-sided\n";
                o += mod + ": extra hyperviscosity about 0.020 (1 - sigma) / sigma = " + hv + " lattice units (accuracy risk R2)\n";
                if (!s.steps.empty()) {
                    const std::vector<ScheduledPass>& seq = s.steps.front().passes;
                    for (std::size_t i = 0; i < seq.size(); ++i) {
                        const ScheduledPass& p = seq[i];
                        if (p.role != PassRole::pass || p.name != "reg_strain") continue;
                        std::string after = "the start of the step";
                        for (std::size_t k = i; k-- > 0;)
                            if (seq[k].role != PassRole::exchange) {
                                after = seq[k].role == PassRole::fused ? "fused" : seq[k].name;
                                break;
                            }
                        const bool pins = std::find(s.pins.begin(), s.pins.end(), p.name) != s.pins.end();
                        o += mod + ": pass " + p.name + " after " + after + ", domain " + p.domain + ": reads " + join(p.reads) + " (u and celltype at the cell and at +-1, +-2 along each axis); writes " + join(p.writes) +
                             (pins ? "; pins the writing flavour" : "") + "; " + std::to_string(traffic_bytes_per_cell(p, reg)) + " B per cell and step (declared fields at the own cell, derived from the declaration)\n";
                    }
                }
                if (const model::FieldSpec* f = reg.fields.find("reg_s"))
                    o += mod + ": state reg_s, " + std::to_string(static_cast<std::uint64_t>(model::elem_bytes(f->elem)) * f->components) + " B per cell, " +
                         (f->persistence == model::Persistence::checkpointed ? "checkpointed" : (f->persistence == model::Persistence::derived ? "derived" : "scratch")) + "\n";
            }
        }
    }

    for (const std::string& pfm : cfg.modules) {
        if (pfm.rfind("phasefield.", 0) != 0) continue;
        const bool d3 = pfm == "phasefield.d3q19";
        const std::string lat = d3 ? "D3Q19" : "D2Q9";
        const auto par = [&](const char* n, double def, std::size_t k = 0) {
            const auto it = cfg.params.find(n);
            return it != cfg.params.end() && it->second.v.size() > k ? it->second.v[k] : def;
        };
        const auto g = [](double v) {
            char b[32];
            std::snprintf(b, sizeof b, "%g", v);
            return std::string(b);
        };
        const double rl = par("rho_light", 1.0), rh = par("rho_heavy", 1.0), nl = par("nu_light", 0.1), nh = par("nu_heavy", 0.1), sg = par("sigma", 0.0), xi = par("xi", 4.0), M = par("mobility", 0.02);
        const double om_phi = 1.0 / (3.0 * M + 0.5), om_l = 1.0 / (3.0 * nl + 0.5), om_h = 1.0 / (3.0 * nh + 0.5);
        o += pfm + ": sets h (phase field, " + lat + ", BGK with the interface source F^phi of [Fa17 eqs. (6)-(9)]) and f (velocity-based hydrodynamics, " + lat +
             ", deviatoric regularised operator with the weighted projector and the per-cell rate omega(phi), factor 1/2 on F_i)\n";
        o += pfm + ": rho_light " + g(rl) + ", rho_heavy " + g(rh) + ", nu_light " + g(nl) + ", nu_heavy " + g(nh) + ", sigma " + g(sg) + ", xi " + g(xi) + ", mobility " + g(M) + ", gravity (" + g(par("gravity", 0.0, 0)) +
             ", " + g(par("gravity", 0.0, 1)) + ", " + g(par("gravity", 0.0, 2)) + ")\n";
        o += pfm + ": beta = 12 sigma / xi = " + g(12.0 * sg / xi) + ", kappa = 3 sigma xi / 2 = " + g(1.5 * sg * xi) + ", omega_phi = " + g(om_phi) + ", omega over phi in [0, 1] from " + g(std::min(om_l, om_h)) + " to " +
             g(std::max(om_l, om_h)) + " (tau linear in phi, [Fa17 eq. (23)])\n";
        o += pfm + ": forces F_s + F_b + F_p + F_mu; F_mu by the relaxed non-equilibrium stress with g_eq(p*, u'), u' = j + (F_s + F_b + F_p) / (2 rho); grad phi and lap phi by [Fa17 eqs. (34), (35)] over " + lat +
             ", a wall neighbour takes the own phi (neutral wetting, 90 degrees)\n";
        if (!s.steps.empty())
            for (const ScheduledPass& p : s.steps.front().passes)
                if (p.role == PassRole::pass && p.name == "pf_phi")
                    o += pfm + ": pass pf_phi after fused, domain " + p.domain + ": reads " + join(p.reads) + ", writes " + join(p.writes) + "; " + std::to_string(traffic_bytes_per_cell(p, reg)) +
                         " B per cell and step (declared fields at the own cell, derived from the declaration)\n";
        const double ratio = rh / rl, limit = d3 ? 10.0 : 1000.0;
        if (ratio > limit) o += pfm + ": warning: density ratio " + g(ratio) + " above the tested range of version 1 (" + g(limit) + " in " + (d3 ? "3D" : "2D") + ")\n";
        if (om_phi > 1.9) o += pfm + ": warning: omega_phi " + g(om_phi) + " > 1.9\n";
        if (M < 0.02) o += pfm + ": warning: mobility " + g(M) + " < 0.02 ([Pub6])\n";
    }

    const bool cum19 = std::find(cfg.modules.begin(), cfg.modules.end(), "collision.cumulant_d3q19") != cfg.modules.end();
    if (cum19 || std::find(cfg.modules.begin(), cfg.modules.end(), "collision.cumulant") != cfg.modules.end()) {
        const auto w2p = cfg.params.find("cum_omega_bulk");
        double w2 = w2p != cfg.params.end() && !w2p->second.v.empty() ? w2p->second.v.front() : 1.0;
        if (ctx.cum_omega_bulk) w2 = *ctx.cum_omega_bulk;
        char cb[160];
        std::snprintf(cb, sizeof cb, "omega_2 %g (run parameter cum_omega_bulk), bulk viscosity zeta = (2/9)(1/omega_2 - 1/2) = %.6g lattice units (derived)", w2, 2.0 / 9.0 * (1.0 / w2 - 0.5));
        o += std::string(cum19 ? "collision.cumulant_d3q19: cumulant collision on D3Q19 (reduced from D3Q27)" : "collision.cumulant: cumulant collision on D3Q27 ([GSPK])") + ", rates 3 to 10 fixed at 1, " + cb + ", Galilean correction of [GSPK eqs. (58)-(63)] on\n";
    }

    std::vector<std::string> cons;
    for (const Consumer& c : ctx.consumers) {
        char share[32];
        std::snprintf(share, sizeof share, "%.1f", c.every == 0 ? 0.0 : 100.0 / static_cast<double>(c.every));
        cons.push_back(c.name + " fields " + join(c.fields, ",") + " start " + std::to_string(c.start) + " every " + std::to_string(c.every) + " (" + share + " % of steps)" +
                       (c.halo ? " halo" : ""));
    }
    o += "consumers: " + join(cons, "; ") + "\n";
    std::vector<std::string> up;
    for (const Consumer& c : ctx.consumers)
        if (c.bring_up) up.push_back(c.name);
    if (!up.empty()) o += "bring-up: moments-only before the frame when a field is stale (consumers " + join(up, ",") + ")\n";

    o += "on demand:\n" + records(s.moments);
    o += "snapshots and statistics: 0 bytes\n";
    o += "exchange transport: none (one block)\n";
    return o;
}

}
