#include <algorithm>
#include <limits>

#include "base/error.hpp"
#include "base/util.hpp"
#include "sim/core/blocks_impl.hpp"

namespace turbolbm::sim {

namespace {

int nonzero(const domain::Offset& o) { return (o[0] != 0 ? 1 : 0) + (o[1] != 0 ? 1 : 0) + (o[2] != 0 ? 1 : 0); }

}

bool BlockGroup::Impl::fault_skips(const model::Section& sec, const domain::Offset& o, bool finalisation) const {
    if (cfg.fault == ExchangeFault::faces_only && sec.mode == model::HaloMode::ddf && nonzero(o) > 1) return true;
    if (cfg.fault == ExchangeFault::no_prepared_moments && finalisation && (sec.name == "rho" || sec.name == "u")) return true;
    if (cfg.fault == ExchangeFault::g_limited_faces && sec.mode == model::HaloMode::ddf && sec.name != first_set && !(o[0] == 1 && o[1] == 0 && o[2] == 0)) return true;
    return false;
}

void BlockGroup::Impl::build_merged() {
    XState& x = xs;
    const std::span<const domain::Block> blocks = part->blocks();
    const std::size_t nb = drivers.size();
    x.kinds = model::exchange_kinds(built[0]->registry, built[0]->config);
    if (x.kinds.empty()) return;
    for (const std::string& k : x.kinds) {
        const model::FieldSpec* f = built[0]->registry.fields.find(k);
        if (f != nullptr && f->kind == model::FieldKind::ddf) {
            ++x.set_kinds;
            x.parity_arg.push_back("parity_" + k);
        }
    }
    for (std::uint32_t b = 0; b < nb; ++b) {
        backend::Device* d = devices[blocks[b].device];
        const auto it = std::find(x.ctx.begin(), x.ctx.end(), d);
        x.ctx_of.push_back(static_cast<std::uint32_t>(it - x.ctx.begin()));
        if (it == x.ctx.end()) x.ctx.push_back(d);
    }

    std::vector<std::vector<std::string>> candidates;
    const auto add_records = [&](const std::vector<ScheduledPass>& passes) {
        for (const ScheduledPass& p : passes)
            if (p.role == PassRole::exchange && p.name != kParticleExchange && !has_sum(p.exchange)) candidates.push_back(distinct_names(p.exchange));
    };
    add_records(schedule.setup);
    for (const StepClass& c : schedule.steps) add_records(c.passes);
    std::vector<std::string> all_sets;
    for (const model::FieldSpec& f : built[0]->registry.fields.fields())
        if (f.kind == model::FieldKind::ddf) all_sets.push_back(f.name);
    candidates.push_back(all_sets);

    x.send.resize(nb);
    x.capacity.assign(nb, 0);
    x.pairs_of.assign(nb, {});
    x.pair_of.assign(nb, std::vector<int>(x.ctx.size(), -1));
    for (std::uint32_t b = 0; b < nb; ++b) {
        std::uint64_t cap = 0;
        for (const std::vector<std::string>& names : candidates) {
            std::uint64_t sum = 0;
            for (const domain::Offset& o : part->offsets(b))
                if (part->neighbour(b, o)) sum += model::message_layout(built[b]->registry, built[b]->config, names, o).bytes;
            cap = std::max(cap, sum);
        }
        cap = std::max<std::uint64_t>(cap, 16);
        x.capacity[b] = cap;
        backend::BufferDesc d;
        d.bytes = cap;
        x.send[b] = devices[blocks[b].device]->allocate(d);
    }

    std::vector<std::array<int, 27>> recv_src(nb);
    for (auto& a : recv_src) a.fill(-1);
    for (std::uint32_t b = 0; b < nb; ++b)
        for (const domain::Offset& o : part->offsets(b)) {
            const std::optional<std::uint32_t> n = part->neighbour(b, o);
            if (!n) continue;
            const std::uint32_t y = *n, c = x.ctx_of[y];
            const std::size_t rc = static_cast<std::size_t>(domain::offset_code(negate(o)));
            if (recv_src[y][rc] >= 0) internal("block " + std::to_string(y) + " receives two messages at offset " + std::to_string(rc));
            recv_src[y][rc] = static_cast<int>(b);
            if (merged_in_place() && c == x.ctx_of[b]) continue;
            if (x.pair_of[b][c] < 0) {
                x.pair_of[b][c] = static_cast<int>(x.pairs.size());
                x.pairs_of[b].push_back(static_cast<std::uint32_t>(x.pairs.size()));
                XPair p;
                p.sender = b;
                p.ctx = c;
                backend::BufferDesc d;
                d.bytes = x.capacity[b];
                p.mirror = x.ctx[c]->allocate(d);
                p.stage = std::make_unique<domain::HostStaged>(x.capacity[b]);
                x.pairs.push_back(std::move(p));
            }
        }

    for (std::uint32_t b = 0; b < nb; ++b) {
        std::vector<std::string> in_program;
        for (const model::KernelInfo& k : built[b]->source.kernels)
            if (k.name.rfind("xpack_", 0) == 0) {
                const model::FieldSpec* f = built[b]->registry.fields.find(k.name.substr(6));
                if (f == nullptr || f->halo != model::HaloMode::sum) in_program.push_back(k.name.substr(6));
            }
        if (in_program != model::exchange_kinds(built[b]->registry, built[b]->config)) {
            std::string a, c;
            for (const std::string& s : x.kinds) a += " " + s;
            for (const std::string& s : in_program) c += " " + s;
            internal("block " + std::to_string(b) + ": the exchange kinds [" + a + " ] differ from the order of the xpack_ kernels of its program [" + c + " ]");
        }
    }

    x.bound_table.assign(nb, {nullptr, nullptr});
    x.readers.assign(nb, {});
    x.reader_blocks.assign(nb, {});
    for (std::uint32_t b = 0; b < nb; ++b) {
        drivers[b]->kernel(std::string(model::kMergedPack)).set("msg", *x.send[b]);
        backend::Kernel& ku = drivers[b]->kernel(std::string(model::kMergedUnpack));
        for (const model::Offset& o : model::block_offsets(built[b]->config.block)) {
            const std::size_t code = static_cast<std::size_t>(model::exchange_offset_code(o));
            const int src = recv_src[b][code];
            const int pi = src >= 0 ? x.pair_of[static_cast<std::size_t>(src)][x.ctx_of[b]] : -1;
            backend::Buffer& buf = src < 0 ? *x.send[b] : (pi >= 0 ? *x.pairs[static_cast<std::size_t>(pi)].mirror : *x.send[static_cast<std::size_t>(src)]);
            ku.set("msg_" + std::to_string(code), buf);
        }
    }

    x.built = true;
    for (const std::vector<std::string>& names : candidates) {
        (void)tables_for(names, false);
        if (cfg.fault == ExchangeFault::no_prepared_moments) (void)tables_for(names, true);
    }
}

const XPoint& BlockGroup::Impl::tables_for(const std::vector<std::string>& names, bool finalisation) {
    const bool fin = finalisation && cfg.fault == ExchangeFault::no_prepared_moments;
    const std::pair<std::vector<std::string>, bool> key{names, fin};
    const auto found = xs.points.find(key);
    if (found != xs.points.end()) return *found->second;

    const std::size_t nb = drivers.size();
    const std::uint64_t wg = std::max<std::uint32_t>(cfg.driver.work_group, 1);
    auto pt = std::make_unique<XPoint>();
    pt->names = names;
    pt->blocks.resize(nb);
    pt->range.assign(xs.pairs.size(), {std::numeric_limits<std::uint64_t>::max(), 0});
    pt->packed.assign(names.size(), 0);
    pt->wblock.assign(xs.pairs.size(), std::numeric_limits<std::uint32_t>::max());
    bool has_ct = false, has_set = false;
    for (const std::string& n : names) {
        has_ct = has_ct || n == "celltype";
        const model::FieldSpec* f = built[0]->registry.fields.find(n);
        has_set = has_set || (f != nullptr && f->halo == model::HaloMode::ddf);
    }
    const bool two_unpack = has_ct && has_set;

    struct Msg {
        std::uint32_t y = 0, code = 0, rcode = 0;
        domain::Offset o{};
        model::MessageLayout layout;
        std::uint64_t base = 0;
    };
    struct Row {
        std::uint64_t entries = 0, msg_off = 0, kind = 0, code = 0;
    };
    std::vector<std::vector<Row>> prow(nb), u1(nb), u2(nb);
    for (std::uint32_t xb = 0; xb < nb; ++xb) {
        std::vector<Msg> msgs;
        for (const domain::Offset& o : part->offsets(xb)) {
            const std::optional<std::uint32_t> n = part->neighbour(xb, o);
            if (!n) continue;
            Msg m;
            m.y = *n;
            m.o = o;
            m.code = static_cast<std::uint32_t>(domain::offset_code(o));
            m.rcode = static_cast<std::uint32_t>(domain::offset_code(negate(o)));
            m.layout = model::message_layout(built[xb]->registry, built[xb]->config, names, o);
            if (m.layout.bytes == 0) continue;
            msgs.push_back(std::move(m));
        }
        std::sort(msgs.begin(), msgs.end(), [&](const Msg& a, const Msg& b) {
            const std::uint32_t ca = xs.ctx_of[a.y], cb = xs.ctx_of[b.y];
            return ca != cb ? ca < cb : a.code < b.code;
        });
        std::uint64_t base = 0;
        XPoint::Block& pb = pt->blocks[xb];
        for (Msg& m : msgs) {
            m.base = base;
            base += m.layout.bytes;
            if (base > xs.capacity[xb])
                internal("block " + std::to_string(xb) + " offset " + std::to_string(m.code) + ": the messages of the record need " + std::to_string(base) + " bytes, the send buffer has " + std::to_string(xs.capacity[xb]));
            const model::MessageLayout rl = model::message_layout(built[m.y]->registry, built[m.y]->config, names, domain::Offset{-m.o[0], -m.o[1], -m.o[2]});
            bool equal = rl.bytes == m.layout.bytes && rl.sections.size() == m.layout.sections.size();
            for (std::size_t i = 0; equal && i < rl.sections.size(); ++i)
                equal = rl.sections[i].name == m.layout.sections[i].name && rl.sections[i].entries == m.layout.sections[i].entries && rl.sections[i].offset == m.layout.sections[i].offset;
            if (!equal)
                internal("the message of block " + std::to_string(xb) + " at offset " + std::to_string(m.code) + " (" + std::to_string(m.layout.bytes) + " bytes) does not match the unpack of block " + std::to_string(m.y) +
                         " at offset " + std::to_string(m.rcode) + " (" + std::to_string(rl.bytes) + " bytes)");
            const int pi = xs.pair_of[xb][xs.ctx_of[m.y]];
            if (pi >= 0) {
                auto& r = pt->range[static_cast<std::size_t>(pi)];
                r.first = std::min(r.first, m.base);
                r.second = std::max(r.second, m.base + m.layout.bytes);
                pt->wblock[static_cast<std::size_t>(pi)] = std::min(pt->wblock[static_cast<std::size_t>(pi)], m.y);
                std::vector<std::uint32_t>& in = pt->blocks[m.y].in_pairs;
                if (std::find(in.begin(), in.end(), static_cast<std::uint32_t>(pi)) == in.end()) in.push_back(static_cast<std::uint32_t>(pi));
            } else if (xs.ctx_of[m.y] != xs.ctx_of[xb]) {
                internal("block " + std::to_string(xb) + " sends to block " + std::to_string(m.y) + " in another context, but the pair has no mirror");
            } else if (m.y != xb) {
                std::vector<std::uint32_t>& in = pt->blocks[m.y].in_senders;
                if (std::find(in.begin(), in.end(), xb) == in.end()) in.push_back(xb);
                std::vector<std::uint32_t>& rd = pb.readers_to;
                if (std::find(rd.begin(), rd.end(), m.y) == rd.end()) rd.push_back(m.y);
            }
            ++pb.messages;
            pb.bytes += m.layout.bytes;
            pb.msgs.push_back(XPoint::Msg{m.code, m.base, m.layout});
            for (const model::Section& sec : m.layout.sections) {
                if (fault_skips(sec, m.o, fin)) continue;
                const auto kit = std::find(xs.kinds.begin(), xs.kinds.end(), sec.name);
                if (kit == xs.kinds.end()) internal("the section '" + sec.name + "' of the record has no exchange kernel");
                const std::uint64_t kind = static_cast<std::uint64_t>(kit - xs.kinds.begin());
                const std::uint64_t moff = m.base + sec.offset;
                prow[xb].push_back(Row{sec.entries, moff, kind, m.code});
                (kind < xs.set_kinds || !two_unpack ? u1 : u2)[m.y].push_back(Row{sec.entries, moff, kind, m.rcode});
                for (std::size_t j = 0; j < names.size(); ++j)
                    if (names[j] == sec.name) pt->packed[j] = 1;
            }
        }
    }
    for (auto& r : pt->range)
        if (r.first == std::numeric_limits<std::uint64_t>::max()) r = {0, 0};
    for (XPoint::Block& pb : pt->blocks) {
        std::sort(pb.in_pairs.begin(), pb.in_pairs.end());
        std::sort(pb.in_senders.begin(), pb.in_senders.end());
        std::sort(pb.readers_to.begin(), pb.readers_to.end());
    }

    for (std::uint32_t b = 0; b < nb; ++b) {
        XPoint::Block& pb = pt->blocks[b];
        std::vector<std::uint64_t> data;
        const auto group = [&](const std::vector<Row>& rows, std::uint32_t& lo, std::uint32_t& hi, std::uint64_t& items) {
            lo = static_cast<std::uint32_t>(data.size() / 4);
            std::uint64_t start = 0;
            for (const Row& r : rows) {
                data.insert(data.end(), {start, r.msg_off, r.kind, r.code});
                start += round_up(r.entries, wg);
            }
            hi = static_cast<std::uint32_t>(data.size() / 4);
            data.insert(data.end(), {start, 0, 0, 0});
            items = start;
        };
        group(prow[b], pb.p_lo, pb.p_hi, pb.p_items);
        group(u1[b], pb.u1_lo, pb.u1_hi, pb.u1_items);
        group(u2[b], pb.u2_lo, pb.u2_hi, pb.u2_items);
        backend::BufferDesc d;
        d.bytes = data.size() * sizeof(std::uint64_t);
        pb.table = devices[part->blocks()[b].device]->allocate(d);
        (void)drivers[b]->queue().write(*pb.table, 0, d.bytes, data.data());
    }
    return *xs.points.emplace(key, std::move(pt)).first->second;
}

std::vector<std::uint32_t> BlockGroup::Impl::merged_parities(const std::vector<std::string>& names, const std::vector<std::pair<std::string, std::uint32_t>>& parity) const {
    std::vector<std::uint32_t> v(xs.set_kinds, 0);
    for (std::size_t i = 0; i < xs.set_kinds; ++i) {
        if (std::find(names.begin(), names.end(), xs.kinds[i]) == names.end()) continue;
        const auto it = std::find_if(parity.begin(), parity.end(), [&](const auto& p) { return p.first == xs.kinds[i]; });
        if (it == parity.end()) internal("the exchange record has no parity for set '" + xs.kinds[i] + "'");
        v[i] = it->second;
    }
    return v;
}

backend::Event BlockGroup::Impl::launch_merged(std::uint32_t b, bool pack, const XPoint::Block& pb, std::uint32_t lo, std::uint32_t hi, std::uint64_t items, const std::vector<std::uint32_t>& parities, backend::Deps deps) {
    backend::Kernel& k = drivers[b]->kernel(pack ? model::kMergedPack : model::kMergedUnpack);
    const backend::Buffer*& bound = xs.bound_table[b][pack ? 0u : 1u];
    if (bound != pb.table.get()) {
        k.set("xtab", *pb.table);
        bound = pb.table.get();
    }
    k.set("row_lo", lo);
    k.set("row_hi", hi);
    for (std::size_t i = 0; i < xs.set_kinds; ++i) k.set(xs.parity_arg[i], parities[i]);
    backend::Launch l;
    l.dims = 1;
    l.local = {static_cast<std::uint32_t>(std::max<std::uint32_t>(cfg.driver.work_group, 1)), 1, 1};
    l.global = {items, 1, 1};
    return drivers[b]->queue().launch(k, l, deps);
}

void BlockGroup::Impl::exchange_merged(const std::vector<ExchangePart>& parts, const std::vector<std::pair<std::string, std::uint32_t>>& parity, bool finalisation) {
    const std::vector<std::string> names = distinct_names(parts);
    const std::size_t nb = drivers.size();
    if (!xs.built) {
        for (std::size_t b = 0; b < nb; ++b) ++counters[b].points;
        return;
    }
    const XPoint& pt = tables_for(names, finalisation);
    const std::vector<std::uint32_t> par = merged_parities(names, parity);
    const std::size_t np = xs.pairs.size();
    const bool logging = xs.log_on;
    std::vector<ExchangeOp>& ops = xs.last_ops;
    if (logging) ops.clear();
    const auto log = [&](std::uint32_t block, ExchangeOp::Kind kind) -> ExchangeOp* {
        if (!logging) return nullptr;
        ops.push_back(ExchangeOp{block, kind, {}});
        return &ops.back();
    };
    const auto flush_all = [&] {
        for (std::uint32_t b = 0; b < nb; ++b) {
            drivers[b]->queue().flush();
            (void)log(b, ExchangeOp::flush);
        }
    };
    std::vector<backend::Event> reads, writes(np), pev(nb), last(nb);
    std::vector<char> packed(nb, 0), launched(nb, 0);
    try {
        for (std::uint32_t b = 0; b < nb; ++b) {
            const XPoint::Block& pb = pt.blocks[b];
            counters[b].messages += pb.messages;
            counters[b].bytes += pb.bytes;
            ++counters[b].points;
            if (pb.p_hi > pb.p_lo) {
                std::vector<backend::Event>& rd = xs.readers[b];
                pev[b] = launch_merged(b, true, pb, pb.p_lo, pb.p_hi, pb.p_items, par, std::span<const backend::Event>(rd));
                if (ExchangeOp* o = log(b, ExchangeOp::pack))
                    for (const std::uint32_t rb : xs.reader_blocks[b]) o->deps.emplace_back(rb, static_cast<int>(ExchangeOp::unpack));
                rd.clear();
                xs.reader_blocks[b].clear();
                packed[b] = 1;
            }
            for (const std::uint32_t pi : xs.pairs_of[b]) {
                const auto [lo, hi] = pt.range[pi];
                if (hi <= lo) continue;
                reads.push_back(xs.pairs[pi].stage->stage(drivers[b]->queue(), *xs.send[b], lo, hi - lo, {}));
                (void)log(b, ExchangeOp::read);
            }
        }
        flush_all();
        if (!reads.empty()) {
            for (backend::Event& ev : reads) ev.wait();
            (void)log(0, ExchangeOp::host_wait);
        }
        for (std::size_t j = 0; j < names.size(); ++j)
            if (pt.packed[j] != 0) ++field_points[field_index.at(names[j])];

        bool wrote = false;
        for (std::size_t pi = 0; pi < np; ++pi) {
            const auto [lo, hi] = pt.range[pi];
            if (hi <= lo) continue;
            XPair& p = xs.pairs[pi];
            writes[pi] = p.stage->deliver(drivers[pt.wblock[pi]]->queue(), *p.mirror, lo, hi - lo, std::span<const backend::Event>(p.mreaders));
            if (ExchangeOp* o = log(pt.wblock[pi], ExchangeOp::write))
                for (const std::uint32_t rb : p.mreader_blocks) o->deps.emplace_back(rb, static_cast<int>(ExchangeOp::unpack));
            p.mreaders.clear();
            p.mreader_blocks.clear();
            wrote = true;
        }
        if (wrote) flush_all();

        std::vector<backend::Event> waits;
        std::vector<std::pair<std::uint32_t, int>> wdeps;
        for (std::uint32_t y = 0; y < nb; ++y) {
            const XPoint::Block& pb = pt.blocks[y];
            waits.clear();
            wdeps.clear();
            for (const std::uint32_t x : pb.in_senders) {
                if (packed[x] == 0) continue;
                waits.push_back(pev[x]);
                if (logging) wdeps.emplace_back(x, static_cast<int>(ExchangeOp::pack));
            }
            for (const std::uint32_t pi : pb.in_pairs) {
                const auto [lo, hi] = pt.range[pi];
                if (hi <= lo) continue;
                waits.push_back(writes[pi]);
                if (logging) wdeps.emplace_back(pt.wblock[pi], static_cast<int>(ExchangeOp::write));
            }
            bool first = true;
            const std::uint32_t lo2[2] = {pb.u1_lo, pb.u2_lo}, hi2[2] = {pb.u1_hi, pb.u2_hi};
            const std::uint64_t items2[2] = {pb.u1_items, pb.u2_items};
            for (int g = 0; g < 2; ++g) {
                if (hi2[g] <= lo2[g]) continue;
                last[y] = launch_merged(y, false, pb, lo2[g], hi2[g], items2[g], par, first ? backend::Deps(waits) : backend::Deps{});
                if (ExchangeOp* o = log(y, ExchangeOp::unpack))
                    if (first) o->deps = wdeps;
                first = false;
                launched[y] = 1;
            }
        }
        flush_all();
        for (std::uint32_t y = 0; y < nb; ++y) {
            if (launched[y] == 0) continue;
            for (const std::uint32_t pi : pt.blocks[y].in_pairs) {
                const auto [lo, hi] = pt.range[pi];
                if (hi <= lo) continue;
                xs.pairs[pi].mreaders.push_back(last[y]);
                xs.pairs[pi].mreader_blocks.push_back(y);
            }
        }
        for (std::uint32_t x = 0; x < nb; ++x) {
            if (packed[x] == 0) continue;
            for (const std::uint32_t y : pt.blocks[x].readers_to) {
                if (launched[y] == 0) continue;
                xs.readers[x].push_back(last[y]);
                xs.reader_blocks[x].push_back(y);
            }
        }
    } catch (...) {
        for (std::size_t b = 0; b < nb; ++b) {
            try {
                drivers[b]->queue().flush();
            } catch (...) {
            }
        }
        for (XPair& p : xs.pairs) {
            p.mreaders.clear();
            p.mreader_blocks.clear();
        }
        for (std::size_t b = 0; b < nb; ++b) {
            xs.readers[b].clear();
            xs.reader_blocks[b].clear();
        }
        throw;
    }
    if (xs.history_on) xs.history.push_back(xs.last_ops);
}

}
