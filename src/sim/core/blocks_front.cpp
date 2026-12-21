#include <algorithm>
#include <cmath>
#include <cstring>

#include "base/error.hpp"
#include "base/exact_sum.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/blocks_impl.hpp"

namespace turbolbm::sim {

void BlockGroup::run_record(std::string_view record) {
    Impl& m = *impl_;
    m.usable();
    if (!m.split) throw Error(ErrorKind::InvalidArgument, "ARCH-20: run_record needs a group with a split axis (an unsplit group is driven through its driver)");
    try {
        m.run_record(record);
        if (record != "moments" && record != "setup") m.after_step();
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

std::vector<RawState> BlockGroup::raw_states() {
    Impl& m = *impl_;
    m.usable();
    try {
        std::vector<RawState> v;
        v.reserve(m.drivers.size());
        for (const auto& d : m.drivers) v.push_back(d->raw_state());
        return v;
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

void BlockGroup::restore(std::span<const RawState> states) {
    Impl& m = *impl_;
    m.usable();
    if (states.size() != m.drivers.size())
        throw Error(ErrorKind::InvalidArgument, "IO-19: restore: " + std::to_string(states.size()) + " block states for a group of " + std::to_string(m.drivers.size()) + " blocks");
    for (std::size_t b = 0; b < states.size(); ++b) {
        const RawState& s = states[b];
        if (s.step != states[0].step) throw Error(ErrorKind::InvalidArgument, "IO-19: restore: block " + std::to_string(b) + " is at step " + std::to_string(s.step) + ", block 0 at step " + std::to_string(states[0].step));
        for (const auto& [name, bytes] : s.fields) {
            const model::FieldSpec* f = m.built[b]->registry.fields.find(name);
            if (f == nullptr || f->kind == model::FieldKind::sparse) continue;
            const std::uint64_t want = m.built[b]->registry.fields.buffer_bytes(name) * f->copies;
            if (bytes.size() != want)
                throw Error(ErrorKind::InvalidArgument, "IO-19: restore: block " + std::to_string(b) + ", field '" + name + "' has " + std::to_string(bytes.size()) + " bytes, the block has " + std::to_string(want) + " (another partition?)");
        }
    }
    try {
        for (auto& [id, s] : m.series)
            if (m.split) m.drain_series(s);
        for (std::size_t b = 0; b < states.size(); ++b) {
            bool sum = false;
            for (const model::FieldSpec& f : m.built[b]->registry.fields.fields()) sum = sum || f.halo == model::HaloMode::sum;
            if (!sum || !m.split) {
                m.drivers[b]->restore(states[b]);
                continue;
            }
            RawState s = states[b];
            for (auto& [name, bytes] : s.fields) {
                const model::FieldSpec* f = m.built[b]->registry.fields.find(name);
                if (f != nullptr && f->halo == model::HaloMode::sum) zero_sum_ghosts(m.part->blocks()[b], f->components * f->copies, model::elem_bytes(f->elem), bytes);
            }
            m.drivers[b]->restore(s);
        }
        for (auto& [id, s] : m.series) s.pending = 0;
        m.host_dirty.clear();
        const std::array<std::uint32_t, 3>& g = m.part->spec().global;
        for (const model::FieldSpec& f : m.built[0]->registry.fields.fields()) {
            if (f.kind != model::FieldKind::sparse || !f.entries || !f.entries->user) continue;
            const std::size_t entry = static_cast<std::size_t>(f.components) * model::elem_bytes(f.elem);
            std::vector<std::pair<std::uint64_t, std::vector<std::byte>>> all;
            for (std::size_t b = 0; b < states.size(); ++b) {
                const auto u = std::find_if(states[b].user_lists.begin(), states[b].user_lists.end(), [&](const UserListState& x) { return x.field == f.name; });
                const auto p = std::find_if(states[b].fields.begin(), states[b].fields.end(), [&](const auto& x) { return x.first == f.name; });
                if (u == states[b].user_lists.end() || p == states[b].fields.end()) continue;
                const std::size_t E = u->cells.size();
                for (std::size_t e = 0; e < E && p->second.size() >= E * entry; ++e) {
                    if (!m.part->is_owned(static_cast<std::uint32_t>(b), u->cells[e])) continue;
                    const auto gc = m.part->global_of(static_cast<std::uint32_t>(b), u->cells[e]);
                    if (!gc) continue;
                    std::vector<std::byte> v(entry);
                    for (std::uint32_t c = 0; c < f.components; ++c)
                        std::memcpy(v.data() + c * model::elem_bytes(f.elem), p->second.data() + (static_cast<std::size_t>(c) * E + e) * model::elem_bytes(f.elem), model::elem_bytes(f.elem));
                    all.emplace_back((*gc)[0] + static_cast<std::uint64_t>(g[0]) * ((*gc)[1] + static_cast<std::uint64_t>(g[1]) * (*gc)[2]), std::move(v));
                }
            }
            std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<std::uint64_t> cells;
            std::vector<std::byte> payload;
            const std::size_t eb = model::elem_bytes(f.elem);
            payload.resize(all.size() * entry);
            for (std::size_t e = 0; e < all.size(); ++e) {
                cells.push_back(all[e].first);
                for (std::uint32_t c = 0; c < f.components; ++c) std::memcpy(payload.data() + (static_cast<std::size_t>(c) * all.size() + e) * eb, all[e].second.data() + c * eb, eb);
            }
            m.lists[f.name] = {std::move(cells), std::move(payload)};
        }
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

std::vector<HealthReport> BlockGroup::check_health() {
    Impl& m = *impl_;
    m.usable();
    try {
        std::vector<HealthReport> v;
        for (std::size_t b = 0; b < m.drivers.size(); ++b) {
            HealthReport h = m.drivers[b]->check_health();
            h.block = static_cast<std::uint32_t>(b);
            v.push_back(h);
        }
        return v;
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

void BlockGroup::invalidate_derived() {
    Impl& m = *impl_;
    m.usable();
    for (const auto& d : m.drivers) d->invalidate_derived();
}

std::size_t BlockGroup::add_force_series(ForceSeries cfg) {
    Impl& m = *impl_;
    m.usable();
    if (!m.drivers[0]->started()) throw Error(ErrorKind::InvalidArgument, "IO-13: add_force_series() before setup() or restore()");
    GroupSeries s;
    try {
        if (!m.split) {
            s.cfg = cfg;
            s.ids.push_back(m.drivers[0]->add_force_series(std::move(cfg)));
        } else {
            std::vector<ForceBody> bodies = cfg.bodies;
            m.default_torque_points(bodies);
            cfg.bodies = std::move(bodies);
            const std::array<std::uint32_t, 3>& g = m.part->spec().global;
            for (const auto& d : m.drivers) d->set_force_extent(g);
            for (const auto& d : m.drivers) s.ids.push_back(d->add_force_series(cfg));
            for (const ForceBody& b : cfg.bodies) {
                double L = 0.0;
                for (std::size_t a = 0; a < 3; ++a) L = std::max(L, static_cast<double>(g[a]) + 1.0 + std::ceil(std::fabs((*b.R)[a])));
                s.s_torque.push_back(exact_scale(8.0 * L));
            }
            s.cfg = std::move(cfg);
        }
    } catch (...) {
        for (std::size_t b = 0; b < s.ids.size(); ++b) m.drivers[b]->remove_force_series(s.ids[b]);
        throw;
    }
    const std::size_t id = m.next_series++;
    m.series.emplace(id, std::move(s));
    return id;
}

std::vector<ForceResult> BlockGroup::take_force_series(std::size_t id) {
    Impl& m = *impl_;
    m.usable();
    const auto it = m.series.find(id);
    if (it == m.series.end()) throw Error(ErrorKind::InvalidArgument, "IO-13: take_force_series: no force series with id " + std::to_string(id));
    GroupSeries& s = it->second;
    try {
        if (!m.split) return m.drivers[0]->take_force_series(s.ids[0]);
        m.drain_series(s);
        std::vector<ForceResult> out = std::move(s.done);
        s.done.clear();
        return out;
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

void BlockGroup::Impl::after_step() {
    for (auto& [id, s] : series) {
        s.pending = drivers[0]->pending_series_samples(s.ids[0]);
        if (s.pending >= s.cfg.flush) drain_series(s);
    }
}

void BlockGroup::set_force_series_point(std::size_t id, std::size_t body, const std::array<double, 3>& R) {
    Impl& m = *impl_;
    m.usable();
    const auto it = m.series.find(id);
    if (it == m.series.end()) throw Error(ErrorKind::InvalidArgument, "IO-13: set_force_series_point: no force series with id " + std::to_string(id));
    GroupSeries& s = it->second;
    try {
        for (std::size_t b = 0; b < s.ids.size(); ++b) m.drivers[b]->set_force_series_point(s.ids[b], body, R);
        if (body < s.cfg.bodies.size()) s.cfg.bodies[body].R = R;
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

void BlockGroup::sample_frame_series() {
    Impl& m = *impl_;
    m.usable();
    try {
        for (const auto& d : m.drivers) d->sample_frame_series();
        if (m.split) m.after_step();
    } catch (const std::exception& e) {
        m.failure = e.what();
        throw;
    }
}

void BlockGroup::Impl::drain_series(GroupSeries& s) {
    const std::size_t nb = drivers.size(), K = s.cfg.bodies.size();
    std::vector<std::vector<RawForceSample>> per(nb);
    for (std::size_t b = 0; b < nb; ++b) per[b] = drivers[b]->take_force_series_raw(s.ids[b]);
    s.pending = 0;
    const std::size_t n = per[0].size();
    for (std::size_t b = 1; b < nb; ++b) {
        bool same = per[b].size() == n;
        for (std::size_t i = 0; same && i < n; ++i) same = per[b][i].step == per[0][i].step && per[b][i].bodies.size() == K;
        if (!same) throw Error(ErrorKind::Internal, "IO-13: block " + std::to_string(b) + " holds other force samples than block 0");
    }
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < K; ++j) {
            std::uint64_t errors = 0;
            for (std::size_t b = 0; b < nb; ++b) errors += per[b][i].bodies[j].errors;
            if (errors != 0) {
                const std::string set = s.cfg.set.empty() ? std::string("f") : s.cfg.set;
                const std::string text = "ARCH-33: " + std::to_string(errors) + " contribution(s) of 'force_" + set + "' exceed their bound (2^2 per force component) or are not finite (body " + std::to_string(j) + ") at step " +
                                         std::to_string(per[0][i].step);
                failure = text;
                throw Error(ErrorKind::Numerical, text);
            }
        }
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < K; ++j) {
            std::array<Fixed128, 12> raw{};
            std::uint64_t nlinks = 0;
            for (std::size_t b = 0; b < nb; ++b) {
                const RawForceSample::Body& body = per[b][i].bodies[j];
                for (std::size_t c = 0; c < 12; ++c) raw[c] += body.raw[c];
                nlinks += body.links;
            }
            std::array<std::uint64_t, 28> w{};
            for (std::size_t c = 0; c < 12; ++c) {
                w[2 * c] = raw[c].lo();
                w[2 * c + 1] = static_cast<std::uint64_t>(raw[c].hi());
            }
            w[2 * 12] = nlinks;
            s.done.push_back(decode_force(w.data(), per[0][i].step, per[0][i].bodies[j].R, per[0][i].bodies[j].s_t));
        }
}

}
