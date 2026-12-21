#include <algorithm>
#include <cstring>

#include "base/error.hpp"
#include "base/exact_sum.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/blocks_impl.hpp"

namespace turbolbm::sim {

IncomingSums BlockGroup::sum_incoming(std::string_view set, ExactScale scale) {
    Impl& m = *impl_;
    m.usable();
    IncomingSums out;
    for (std::size_t b = 0; b < m.drivers.size(); ++b) {
        const IncomingSums s = m.drivers[b]->sum_incoming(set, scale);
        if (b == 0) {
            out = s;
            continue;
        }
        if (s.s != out.s || s.step != out.step) throw Error(ErrorKind::InvalidArgument, "ARCH-33: block " + std::to_string(b) + " reports scale " + std::to_string(s.s) + " at step " + std::to_string(s.step) + ", block 0 scale " + std::to_string(out.s) + " at step " + std::to_string(out.step));
        out.cells += s.cells;
        out.mass_raw += s.mass_raw;
        for (std::size_t a = 0; a < 3; ++a) out.momentum_raw[a] += s.momentum_raw[a];
    }
    return out;
}

FsCurvatureSums BlockGroup::fs_curvature(float kappa_t) {
    Impl& m = *impl_;
    m.usable();
    FsCurvatureSums out;
    for (std::size_t b = 0; b < m.drivers.size(); ++b) {
        const FsCurvatureSums s = m.drivers[b]->fs_curvature(kappa_t);
        out.count += s.count;
        out.abs_dev_raw += s.abs_dev_raw;
        out.sum_raw += s.sum_raw;
    }
    out.abs_dev = out.abs_dev_raw.to_double(exact_scale(2.0));
    out.sum = out.sum_raw.to_double(exact_scale(1.0));
    return out;
}

FsMassSums BlockGroup::fs_mass_total() {
    Impl& m = *impl_;
    m.usable();
    FsMassSums out;
    for (std::size_t b = 0; b < m.drivers.size(); ++b) {
        const FsMassSums s = m.drivers[b]->fs_mass_total();
        if (b == 0) out.s = s.s;
        else if (s.s != out.s) throw Error(ErrorKind::InvalidArgument, "ARCH-33: the blocks use different scales for fs_mass_total");
        out.n_f += s.n_f;
        out.n_i += s.n_i;
        out.n_g += s.n_g;
        out.n_inv5 += s.n_inv5;
        out.mass_raw += s.mass_raw;
        out.fluid_mass_raw += s.fluid_mass_raw;
    }
    out.mass = out.mass_raw.to_double(out.s);
    out.fluid_mass = out.fluid_mass_raw.to_double(out.s);
    return out;
}

void BlockGroup::set_sparse_list(std::string_view field, std::vector<std::uint64_t> global_cells, std::vector<std::byte> payload) {
    Impl& m = *impl_;
    m.usable();
    const model::FieldSpec* f = m.built[0]->registry.fields.find(field);
    if (f == nullptr || f->kind != model::FieldKind::sparse || !f->entries || !f->entries->user)
        throw Error(ErrorKind::InvalidArgument, "ARCH-47: field '" + std::string(field) + "' has no user-written list");
    const std::uint64_t N = m.global_cells();
    for (std::size_t i = 0; i < global_cells.size(); ++i) {
        const std::string at = "ARCH-47: list of '" + std::string(field) + "', position " + std::to_string(i) + " (cell " + std::to_string(global_cells[i]) + "): ";
        if (global_cells[i] >= N) throw Error(ErrorKind::InvalidArgument, at + "the cell is outside the grid");
        if (i > 0 && global_cells[i] <= global_cells[i - 1]) throw Error(ErrorKind::InvalidArgument, at + "the cells are not strictly ascending");
    }
    const std::size_t entry = static_cast<std::size_t>(f->components) * model::elem_bytes(f->elem);
    if (payload.size() != global_cells.size() * entry)
        throw Error(ErrorKind::InvalidArgument, "ARCH-47: list of '" + std::string(field) + "': the payload has " + std::to_string(payload.size()) + " bytes, " + std::to_string(global_cells.size()) + " entries of " +
                                                    std::to_string(f->components) + " element(s) need " + std::to_string(global_cells.size() * entry));
    const std::array<std::uint32_t, 3>& g = m.part->spec().global;
    const std::span<const domain::Block> blocks = m.part->blocks();
    for (std::size_t b = 0; b < m.drivers.size(); ++b) {
        std::vector<std::uint64_t> cells;
        std::vector<std::byte> bytes;
        for (std::uint64_t n = 0; n < blocks[b].cells_padded(); ++n) {
            const std::optional<std::array<std::uint32_t, 3>> gc = m.part->global_of(static_cast<std::uint32_t>(b), n);
            if (!gc) continue;
            const std::uint64_t lin = (*gc)[0] + static_cast<std::uint64_t>(g[0]) * ((*gc)[1] + static_cast<std::uint64_t>(g[1]) * (*gc)[2]);
            const auto it = std::lower_bound(global_cells.begin(), global_cells.end(), lin);
            if (it == global_cells.end() || *it != lin) continue;
            cells.push_back(n);
            const std::size_t at = static_cast<std::size_t>(it - global_cells.begin()) * entry;
            bytes.insert(bytes.end(), payload.begin() + static_cast<std::ptrdiff_t>(at), payload.begin() + static_cast<std::ptrdiff_t>(at + entry));
        }
        m.drivers[b]->set_sparse_list(field, std::move(cells), std::move(bytes));
    }
    m.lists[std::string(field)] = {std::move(global_cells), std::move(payload)};
}

std::vector<std::uint64_t> BlockGroup::user_list_cells(std::string_view field) const {
    const Impl& m = *impl_;
    const std::array<std::uint32_t, 3>& g = m.part->spec().global;
    std::vector<std::uint64_t> out;
    for (std::size_t b = 0; b < m.drivers.size(); ++b)
        for (const std::uint64_t local : m.drivers[b]->user_list_cells(field)) {
            if (!m.part->is_owned(static_cast<std::uint32_t>(b), local)) continue;
            const auto gc = m.part->global_of(static_cast<std::uint32_t>(b), local);
            if (gc) out.push_back((*gc)[0] + static_cast<std::uint64_t>(g[0]) * ((*gc)[1] + static_cast<std::uint64_t>(g[1]) * (*gc)[2]));
        }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

void BlockGroup::Impl::default_torque_points(std::vector<ForceBody>& given) const {
    const auto list = lists.find("body_id");
    const std::array<std::uint32_t, 3>& g = part->spec().global;
    for (std::size_t j = 0; j < given.size(); ++j) {
        ForceBody& b = given[j];
        const bool by_id = b.id >= 1, by_user = b.user >= 1 && b.user <= 3;
        if (by_id == by_user || (b.user != 0 && !by_user)) break;
        if (b.R || !by_id) continue;
        std::array<std::int64_t, 3> sum{0, 0, 0};
        std::int64_t count = 0;
        if (list != lists.end()) {
            const std::vector<std::uint64_t>& cells = list->second.first;
            const std::vector<std::byte>& payload = list->second.second;
            for (std::size_t e = 0; e < cells.size() && (e + 1) * 4 <= payload.size(); ++e) {
                std::uint32_t id = 0;
                std::memcpy(&id, payload.data() + e * 4, 4);
                if (id != b.id) continue;
                sum[0] += static_cast<std::int64_t>(cells[e] % g[0]);
                sum[1] += static_cast<std::int64_t>((cells[e] / g[0]) % g[1]);
                sum[2] += static_cast<std::int64_t>(cells[e] / (static_cast<std::uint64_t>(g[0]) * g[1]));
                ++count;
            }
        }
        if (count == 0) throw Error(ErrorKind::InvalidArgument, "CORE-24: body " + std::to_string(b.id) + " has no listed cell");
        b.R = std::array<double, 3>{static_cast<double>(sum[0]) / static_cast<double>(count), static_cast<double>(sum[1]) / static_cast<double>(count), static_cast<double>(sum[2]) / static_cast<double>(count)};
    }
}

std::vector<ForceResult> BlockGroup::forces(std::string_view set, std::span<const ForceBody> bodies) {
    Impl& m = *impl_;
    m.usable();
    if (!m.drivers[0]->started()) throw Error(ErrorKind::InvalidArgument, "CORE-23: forces() before setup()");
    std::vector<ForceBody> given(bodies.begin(), bodies.end());
    m.default_torque_points(given);
    const std::array<std::uint32_t, 3>& g = m.part->spec().global;
    for (const auto& d : m.drivers) d->set_force_extent(g);
    std::vector<std::array<Fixed128, 12>> raw;
    std::vector<std::uint64_t> links;
    std::vector<ForceResult> first;
    for (std::size_t b = 0; b < m.drivers.size(); ++b) {
        const std::vector<ForceResult> r = m.drivers[b]->forces(set, given);
        if (b == 0) {
            first = r;
            raw.assign(r.size(), std::array<Fixed128, 12>{});
            links.assign(r.size(), 0);
        }
        if (r.size() != first.size() || (!r.empty() && (r[0].step != first[0].step))) throw Error(ErrorKind::InvalidArgument, "CORE-23: block " + std::to_string(b) + " returns another number of bodies or another step than block 0");
        for (std::size_t j = 0; j < r.size(); ++j) {
            if (r[j].s_torque != first[j].s_torque) throw Error(ErrorKind::InvalidArgument, "CORE-23: block " + std::to_string(b) + " uses another torque scale than block 0");
            for (std::size_t c = 0; c < 12; ++c) raw[j][c] += r[j].raw[c];
            links[j] += r[j].links;
        }
    }
    std::vector<ForceResult> out;
    for (std::size_t j = 0; j < first.size(); ++j) {
        std::array<std::uint64_t, 28> w{};
        for (std::size_t c = 0; c < 12; ++c) {
            w[2 * c] = raw[j][c].lo();
            w[2 * c + 1] = static_cast<std::uint64_t>(raw[j][c].hi());
        }
        w[2 * 12] = links[j];
        out.push_back(decode_force(w.data(), first[j].step, *given[j].R, first[j].s_torque));
    }
    return out;
}

}
