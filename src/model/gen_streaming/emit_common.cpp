#include "model/gen_streaming/emit_common.hpp"

#include <string>

#include "base/error.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"

namespace turbolbm::model::inplace {

SetPlan::SetPlan(const SetContext& c)
    : ctx(c), s(c.set.name), q(c.lat.q), tables(slot_tables(c.lat)), np((check_block(c.lat, c.block), c.block.cells_padded())), one_step(c.wall == WallMode::one_step) {}

void emit_head(Emitter& e, const std::string& head) {
    e.line("__attribute__((always_inline))");
    e.line(head);
}

std::string ul(std::uint64_t v) { return std::to_string(v) + "ul"; }

void emit_ab_prologue(Emitter& e, const SetPlan& p) {
    for (int i = 1; i < p.q; i += 2) {
        const std::string lo = ul(static_cast<std::uint64_t>(i) * p.np), hi = ul(static_cast<std::uint64_t>(i + 1) * p.np);
        const std::string si = std::to_string(i);
        e.line("const ulong a" + si + " = parity ? " + lo + " : " + hi + ", b" + si + " = parity ? " + hi + " : " + lo + ";");
    }
}

void emit_nb_prologue(Emitter& e, const SetPlan& p, bool all) {
    for (int k = 1; k < p.q; k += all ? 1 : 2) {
        const auto& c = p.ctx.lat.c[static_cast<std::size_t>(k)];
        e.line("const index_t nb" + std::to_string(k) + " = " + p.ctx.index.neighbour(c[0], c[1], c[2]) + ";");
    }
}

std::string cell_expr(int dir) { return dir == 0 ? "(ulong)n" : "(ulong)nb" + std::to_string(dir); }

std::string slot_name(int k, int slot) {
    if (slot == 0) return "";
    const int i = (k % 2 == 1) ? k : k - 1;
    if (slot == i) return "a" + std::to_string(i);
    if (slot == i + 1) return "b" + std::to_string(i);
    throw Error(ErrorKind::Configuration, "streaming.inplace: slot " + std::to_string(slot) + " does not belong to the pair of direction " + std::to_string(k));
}

std::string wall_test(const SetPlan& p, int k) {
    return p.s + "_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)nb" + std::to_string(k) + "))";
}

namespace {
std::string cell_slot(int k, const SlotRef& r) {
    const std::string slot = slot_name(k, r.slot);
    return slot.empty() ? cell_expr(r.dir) : cell_expr(r.dir) + " + " + slot;
}
}

std::string store_address_text(const SetPlan& p, unsigned parity, int k, bool select) {
    const SlotRef regular = store_target(p.tables, p.ctx.wall, parity, k, false);
    if (!select || k == 0) return cell_slot(k, regular);
    const SlotRef redirected = store_target(p.tables, WallMode::one_step, parity, k, true);
    return cell_expr(regular.dir) + " + (" + wall_test(p, k) + " ? " + slot_name(k, redirected.slot) + " : " + slot_name(k, regular.slot) + ")";
}

std::string load_address_text(const SetPlan& p, int k) { return cell_slot(k, p.tables.load[1][static_cast<std::size_t>(k)]); }

}
