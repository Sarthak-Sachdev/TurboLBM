#include "sim/io/checkpoint/partition.hpp"

#include <algorithm>
#include <cstring>
#include <string>

#include "base/error.hpp"
#include "model/program/host_finalise.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::sim::ckpt {

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
constexpr u64 kNone = ~0ull;

[[noreturn]] void refuse(const std::string& message) { throw Error(ErrorKind::InvalidArgument, "IO-20: " + message); }

struct Stored {
    std::array<std::vector<u32>, 3> origins;
    std::array<u32, 3> nb{1, 1, 1};
    std::array<u32, 3> pad{};
    std::vector<u32> block_at;
    std::vector<std::array<u32, 3>> padded;
    std::vector<u64> cells;
};

Stored stored_layout(const Meta& meta) {
    Stored s;
    const std::vector<BlockPlace>& parts = meta.partition;
    if (parts.empty()) refuse("the checkpoint holds no block");
    for (std::size_t a = 0; a < 3; ++a) {
        for (const BlockPlace& p : parts) s.origins[a].push_back(p.offset[a]);
        std::sort(s.origins[a].begin(), s.origins[a].end());
        s.origins[a].erase(std::unique(s.origins[a].begin(), s.origins[a].end()), s.origins[a].end());
        s.nb[a] = static_cast<u32>(s.origins[a].size());
        s.pad[a] = parts[0].split[a] ? parts[0].halo : 0u;
    }
    if (static_cast<u64>(s.nb[0]) * s.nb[1] * s.nb[2] != parts.size()) refuse("the stored blocks are not a Cartesian cut of the grid");
    s.block_at.assign(parts.size(), ~0u);
    for (std::size_t b = 0; b < parts.size(); ++b) {
        const BlockPlace& p = parts[b];
        u32 bc[3];
        for (std::size_t a = 0; a < 3; ++a) {
            bc[a] = static_cast<u32>(std::lower_bound(s.origins[a].begin(), s.origins[a].end(), p.offset[a]) - s.origins[a].begin());
            const u32 end = bc[a] + 1 < s.nb[a] ? s.origins[a][bc[a] + 1] : meta.shape[a];
            if (p.offset[a] + p.owned[a] != end || p.split[a] != parts[0].split[a] || (p.split[a] && p.halo != parts[0].halo))
                refuse("the stored block " + std::to_string(b) + " does not fit the Cartesian cut of the other blocks");
        }
        u32& slot = s.block_at[bc[0] + s.nb[0] * (bc[1] + static_cast<u64>(s.nb[1]) * bc[2])];
        if (slot != ~0u) refuse("two stored blocks start at the same cell");
        slot = static_cast<u32>(b);
        std::array<u32, 3> pd{p.owned[0] + 2 * s.pad[0], p.owned[1] + 2 * s.pad[1], p.owned[2] + 2 * s.pad[2]};
        s.padded.push_back(pd);
        s.cells.push_back(static_cast<u64>(pd[0]) * pd[1] * pd[2]);
    }
    return s;
}

struct CellMap {
    std::vector<u32> block;
    std::vector<u64> index;
};

CellMap map_block(const domain::Partition& target, u32 t, const Stored& st) {
    const domain::Block& blk = target.blocks()[t];
    const std::array<u32, 3>& g = target.spec().global;
    const std::array<u32, 3> pd = blk.padded(), pad = blk.pad();
    std::array<std::vector<long long>, 3> sbc, sloc;
    for (std::size_t a = 0; a < 3; ++a) {
        sbc[a].assign(pd[a], -1);
        sloc[a].assign(pd[a], -1);
        for (u32 l = 0; l < pd[a]; ++l) {
            long long v = static_cast<long long>(blk.origin[a]) + l - pad[a];
            if (v < 0 || v >= g[a]) v = target.spec().periodic[a] ? ((v % g[a]) + g[a]) % g[a] : -1;
            if (v < 0) continue;
            const auto it = std::upper_bound(st.origins[a].begin(), st.origins[a].end(), static_cast<u32>(v));
            const std::size_t bc = static_cast<std::size_t>(it - st.origins[a].begin()) - 1;
            sbc[a][l] = static_cast<long long>(bc);
            sloc[a][l] = v - static_cast<long long>(st.origins[a][bc]) + st.pad[a];
        }
    }
    CellMap m;
    const u64 np = blk.cells_padded();
    m.block.assign(np, 0);
    m.index.assign(np, kNone);
    u64 n = 0;
    for (u32 z = 0; z < pd[2]; ++z)
        for (u32 y = 0; y < pd[1]; ++y)
            for (u32 x = 0; x < pd[0]; ++x, ++n) {
                if (sbc[0][x] < 0 || sbc[1][y] < 0 || sbc[2][z] < 0) continue;
                const u32 s = st.block_at[static_cast<u64>(sbc[0][x]) + st.nb[0] * (static_cast<u64>(sbc[1][y]) + static_cast<u64>(st.nb[1]) * sbc[2][z])];
                const std::array<u32, 3>& sp = st.padded[s];
                m.block[n] = s;
                m.index[n] = static_cast<u64>(sloc[0][x]) + sp[0] * (static_cast<u64>(sloc[1][y]) + static_cast<u64>(sp[1]) * sloc[2][z]);
            }
    return m;
}

const std::vector<std::byte>* find_bytes(const RawState& s, std::string_view name) {
    for (const auto& f : s.fields)
        if (f.first == name) return &f.second;
    return nullptr;
}

}

std::vector<RawState> repartition(const Loaded& loaded, const domain::Partition& target, std::span<const model::FieldRegistry* const> regs, const model::ModuleRegistry* modules, RepartitionFault fault) {
    const Meta& meta = loaded.meta;
    const std::vector<RawState>& states = loaded.states;
    const std::span<const domain::Block> tblocks = target.blocks();
    if (states.empty() || states.size() != meta.partition.size()) refuse("the checkpoint holds " + std::to_string(states.size()) + " block states for " + std::to_string(meta.partition.size()) + " stored blocks");
    if (regs.size() != tblocks.size()) refuse(std::to_string(regs.size()) + " registries for a target of " + std::to_string(tblocks.size()) + " blocks");
    if (meta.shape != target.spec().global) refuse("the target partition covers another grid than the checkpoint");
    const Stored st = stored_layout(meta);
    for (std::size_t t = 0; t < tblocks.size(); ++t)
        if (regs[t] == nullptr || regs[t]->block().owned != tblocks[t].owned || regs[t]->block().split != tblocks[t].split || regs[t]->block().cells_padded() != tblocks[t].cells_padded())
            refuse("the registry of target block " + std::to_string(t) + " does not describe the block of the partition");

    const RawState& s0 = states[0];
    for (std::size_t s = 0; s < states.size(); ++s) {
        const RawState& x = states[s];
        if (x.step != s0.step || x.parity != s0.parity || x.valid != s0.valid || x.prepared != s0.prepared)
            refuse("stored block " + std::to_string(s) + " differs from block 0 in step, parity, valid times or prepared fields");
        if (x.fields.size() != s0.fields.size()) refuse("stored block " + std::to_string(s) + " holds " + std::to_string(x.fields.size()) + " fields, block 0 holds " + std::to_string(s0.fields.size()));
        for (std::size_t i = 0; i < x.fields.size(); ++i) {
            if (x.fields[i].first != s0.fields[i].first) refuse("stored block " + std::to_string(s) + ": field " + std::to_string(i) + " is '" + x.fields[i].first + "', in block 0 '" + s0.fields[i].first + "'");
            const model::FieldSpec* f = regs[0]->find(x.fields[i].first);
            if (f == nullptr) refuse("the checkpoint holds the field '" + x.fields[i].first + "', which the model does not have");
            if (f->kind == model::FieldKind::sparse) continue;
            const u64 want = st.cells[s] * f->components * f->copies * model::elem_bytes(f->elem);
            if (x.fields[i].second.size() != want)
                refuse("stored block " + std::to_string(s) + ", field '" + f->name + "' has " + std::to_string(x.fields[i].second.size()) + " bytes, its block needs " + std::to_string(want));
        }
    }

    std::vector<RawState> out(tblocks.size());
    for (RawState& o : out) {
        o.step = s0.step;
        o.parity = s0.parity;
        o.valid = s0.valid;
        o.prepared = s0.prepared;
        for (const auto& f : s0.fields) o.fields.emplace_back(f.first, std::vector<std::byte>{});
    }

    {
        std::size_t with = 0;
        for (const RawState& x : states) with += x.particles ? 1u : 0u;
        if (with != 0 && with != states.size()) refuse("only " + std::to_string(with) + " of the " + std::to_string(states.size()) + " stored blocks hold a particle record");
        if (with != 0) {
            std::vector<lagrangian::ParticleImage> images;
            for (const RawState& x : states) images.push_back(*x.particles);
            const lagrangian::ParticleImage merged = lagrangian::merge_images(images);
            const auto owner_of = [&](const lagrangian::ParticleRecord& r) {
                std::array<u32, 3> key{};
                for (int a = 0; a < 3; ++a) {
                    const std::int64_t L = meta.shape[a], i = r.index[a];
                    key[a] = static_cast<u32>(target.spec().periodic[a] ? ((i % L) + L) % L : std::min<std::int64_t>(std::max<std::int64_t>(i, 0), L - 1));
                }
                return target.owner(key);
            };
            std::vector<lagrangian::ParticleImage> parts(tblocks.size());
            if (fault == RepartitionFault::particles_stored_order) {
                for (const RawState& x : states)
                    for (const lagrangian::ParticleRecord& r : x.particles->owned) parts[owner_of(r)].owned.push_back(r);
                for (lagrangian::ParticleImage& im : parts) im.allow_unsorted_owned = true;
            } else {
                for (const lagrangian::ParticleRecord& r : merged.owned) parts[owner_of(r)].owned.push_back(r);
            }
            for (std::size_t t = 0; t < tblocks.size(); ++t) {
                parts[t].state.next_id = merged.state.next_id;
                if (t == 0) {
                    parts[t].state.lost_count = merged.state.lost_count;
                    parts[t].state.lost_force = merged.state.lost_force;
                }
                out[t].particles = std::move(parts[t]);
            }
        }
    }

    bool has_sparse = false, has_rule_list = false;
    for (const auto& f : s0.fields) {
        const model::FieldSpec* spec = regs[0]->find(f.first);
        if (spec->kind != model::FieldKind::sparse) continue;
        has_sparse = true;
        if (!(spec->entries && spec->entries->user)) has_rule_list = true;
    }

    if (modules == nullptr) throw Error(ErrorKind::InvalidArgument, "IO-20: repartition needs the module registry that parses the classes of the sparse lists");
    const model::ModuleRegistry* mods = modules;
    model::ModelConfig cfg0 = meta.config;
    cfg0.block = regs[0]->block();
    const model::ActiveSet active = model::resolve(*mods, cfg0);
    const model::ModelRegistry layout = model::build_registry(active, cfg0);
    std::size_t ct_index = s0.fields.size();
    for (std::size_t i = 0; i < s0.fields.size(); ++i)
        if (s0.fields[i].first == "celltype") ct_index = i;
    if (ct_index == s0.fields.size()) refuse("the checkpoint holds no cell-type field");
    std::vector<std::byte> beyond(model::elem_bytes(regs[0]->find("celltype")->elem), std::byte{0});
    if (const model::BitGroup* kind = layout.celltypes.find("kind")) {
        const u32 code = kind->code("wall");
        std::memcpy(beyond.data(), &code, std::min<std::size_t>(beyond.size(), sizeof code));
    }

    std::vector<std::vector<std::vector<u64>>> stored_cells(states.size(), std::vector<std::vector<u64>>(s0.fields.size()));
    if (has_sparse) {
        for (std::size_t s = 0; s < states.size(); ++s) {
            model::ModelConfig cfg_s = meta.config;
            cfg_s.block = model::BlockGeometry{meta.partition[s].owned, meta.partition[s].split, meta.partition[s].split[0] || meta.partition[s].split[1] || meta.partition[s].split[2] ? meta.partition[s].halo : 0u};
            std::vector<model::UserList> user;
            for (std::size_t i = 0; i < s0.fields.size(); ++i) {
                const model::FieldSpec* f = regs[0]->find(s0.fields[i].first);
                if (f->kind != model::FieldKind::sparse || !(f->entries && f->entries->user)) continue;
                model::UserList l;
                l.field = f->name;
                for (const UserListState& u : states[s].user_lists)
                    if (u.field == f->name) l.cells = u.cells;
                l.payload = states[s].fields[i].second;
                if (l.payload.size() != l.cells.size() * f->components * model::elem_bytes(f->elem))
                    refuse("stored block " + std::to_string(s) + ", user list '" + f->name + "': the payload has " + std::to_string(l.payload.size()) + " bytes, its list of " + std::to_string(l.cells.size()) +
                           " entries needs " + std::to_string(l.cells.size() * f->components * model::elem_bytes(f->elem)));
                stored_cells[s][i] = l.cells;
                user.push_back(std::move(l));
            }
            if (!has_rule_list) continue;
            const model::ModelRegistry reg_s = model::build_registry(active, cfg_s);
            const std::vector<std::byte>& ct = states[s].fields[ct_index].second;
            const model::FinaliseInput in{*mods, active, reg_s, cfg_s, std::span<const std::byte>(ct.data(), ct.size()),
                                          [&](std::string_view name) {
                                              const std::vector<std::byte>* b = find_bytes(states[s], name);
                                              if (b == nullptr) refuse("the checkpoint has no field '" + std::string(name) + "'");
                                              return *b;
                                          },
                                          {}, std::move(user)};
            const model::FinaliseOutput rebuilt = model::host_finalise(in);
            for (const model::SparseList& l : rebuilt.sparse)
                for (std::size_t i = 0; i < s0.fields.size(); ++i)
                    if (s0.fields[i].first == l.field) stored_cells[s][i] = l.cells;
        }
        for (std::size_t s = 0; s < states.size(); ++s)
            for (std::size_t i = 0; i < s0.fields.size(); ++i) {
                const model::FieldSpec* f = regs[0]->find(s0.fields[i].first);
                if (f->kind != model::FieldKind::sparse) continue;
                const u64 want = stored_cells[s][i].size() * f->components * model::elem_bytes(f->elem);
                if (states[s].fields[i].second.size() != want)
                    refuse("stored block " + std::to_string(s) + ", sparse field '" + f->name + "': the payload has " + std::to_string(states[s].fields[i].second.size()) + " bytes, its list of " +
                           std::to_string(stored_cells[s][i].size()) + " entries needs " + std::to_string(want));
        }
    }

    for (std::size_t t = 0; t < tblocks.size(); ++t) {
        const CellMap map = map_block(target, static_cast<u32>(t), st);
        const u64 npt = tblocks[t].cells_padded();
        RawState& o = out[t];

        for (std::size_t i = 0; i < s0.fields.size(); ++i) {
            const model::FieldSpec* f = regs[t]->find(s0.fields[i].first);
            if (f->kind == model::FieldKind::sparse) continue;
            const std::size_t eb = model::elem_bytes(f->elem), comps = static_cast<std::size_t>(f->components) * f->copies;
            const bool wall_word = i == ct_index;
            std::vector<std::byte>& dst = o.fields[i].second;
            dst.assign(npt * comps * eb, std::byte{0});
            for (std::size_t c = 0; c < comps; ++c)
                for (u64 n = 0; n < npt; ++n) {
                    std::byte* d = dst.data() + (c * npt + n) * eb;
                    if (map.index[n] == kNone) {
                        if (wall_word) std::memcpy(d, beyond.data(), eb);
                        continue;
                    }
                    std::memcpy(d, states[map.block[n]].fields[i].second.data() + (c * st.cells[map.block[n]] + map.index[n]) * eb, eb);
                }
        }
        if (!has_sparse) continue;

        std::vector<model::UserList> user;
        std::vector<std::size_t> rule_fields;
        for (std::size_t i = 0; i < s0.fields.size(); ++i) {
            const model::FieldSpec* f = regs[t]->find(s0.fields[i].first);
            if (f->kind != model::FieldKind::sparse) continue;
            if (!(f->entries && f->entries->user)) {
                rule_fields.push_back(i);
                continue;
            }
            const std::size_t eb = model::elem_bytes(f->elem), comps = f->components;
            model::UserList l;
            l.field = f->name;
            std::vector<std::pair<std::uint32_t, std::size_t>> from;
            bool any = false;
            for (const auto& c : stored_cells) any = any || !c[i].empty();
            if (any)
                for (u64 n = 0; n < npt; ++n) {
                    if (map.index[n] == kNone) continue;
                    const std::vector<u64>& list = stored_cells[map.block[n]][i];
                    const auto it = std::lower_bound(list.begin(), list.end(), map.index[n]);
                    if (it == list.end() || *it != map.index[n]) continue;
                    l.cells.push_back(n);
                    from.emplace_back(map.block[n], static_cast<std::size_t>(it - list.begin()));
                }
            const std::size_t E = l.cells.size();
            l.payload.assign(E * comps * eb, std::byte{0});
            for (std::size_t e = 0; e < E; ++e)
                for (std::size_t c = 0; c < comps; ++c) {
                    const std::size_t Es = stored_cells[from[e].first][i].size();
                    std::memcpy(l.payload.data() + (c * E + e) * eb, states[from[e].first].fields[i].second.data() + (c * Es + from[e].second) * eb, eb);
                }
            o.fields[i].second = l.payload;
            o.user_lists.push_back(UserListState{f->name, l.cells});
            user.push_back(std::move(l));
        }
        if (rule_fields.empty()) continue;
        model::ModelConfig cfg_t = meta.config;
        cfg_t.block = regs[t]->block();
        const model::ModelRegistry reg_t = model::build_registry(active, cfg_t);
        const std::vector<std::byte>& ct = o.fields[ct_index].second;
        const model::FinaliseInput in{*mods, active, reg_t, cfg_t, std::span<const std::byte>(ct.data(), ct.size()),
                                      [&](std::string_view name) {
                                          const std::vector<std::byte>* b = find_bytes(o, name);
                                          if (b == nullptr) refuse("the new state has no field '" + std::string(name) + "'");
                                          return *b;
                                      },
                                      {}, std::move(user)};
        const model::FinaliseOutput rebuilt = model::host_finalise(in);
        for (const std::size_t i : rule_fields) {
            const model::FieldSpec* f = regs[t]->find(s0.fields[i].first);
            const model::SparseList* list = nullptr;
            for (const model::SparseList& l : rebuilt.sparse)
                if (l.field == f->name) list = &l;
            if (list == nullptr) refuse("the host step builds no list for the sparse field '" + f->name + "'");
            const std::size_t eb = model::elem_bytes(f->elem), comps = f->components, E = list->cells.size();
            std::vector<std::byte> payload = list->payload;
            payload.resize(E * comps * eb, std::byte{0});
            for (std::size_t e = 0; e < E; ++e) {
                const u64 n = list->cells[e];
                if (map.index[n] == kNone) continue;
                const std::vector<u64>& sl = stored_cells[map.block[n]][i];
                const auto it = std::lower_bound(sl.begin(), sl.end(), map.index[n]);
                if (it == sl.end() || *it != map.index[n]) {
                    if (target.is_owned(static_cast<u32>(t), n)) refuse("target block " + std::to_string(t) + ", sparse field '" + f->name + "': the owned cell " + std::to_string(n) + " has an entry that no stored entry covers (the rule differs from the one of the checkpoint)");
                    continue;
                }
                const std::size_t es = static_cast<std::size_t>(it - sl.begin()), Es = sl.size();
                for (std::size_t c = 0; c < comps; ++c) std::memcpy(payload.data() + (c * E + e) * eb, states[map.block[n]].fields[i].second.data() + (c * Es + es) * eb, eb);
            }
            o.fields[i].second = std::move(payload);
        }
    }
    return out;
}

}
