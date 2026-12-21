#include "sim/core/blocks_test.hpp"

#include <algorithm>

#include "base/error.hpp"
#include "sim/core/blocks_impl.hpp"

namespace turbolbm::sim {

const std::vector<ExchangeOp>& last_exchange_ops(const BlockGroup& g) { return BlockGroupTestAccess::impl(g).xs.last_ops; }

void set_exchange_op_log(BlockGroup& g, bool on) {
    XState& x = BlockGroupTestAccess::impl(g).xs;
    x.log_on = on;
    if (!on) {
        x.last_ops.clear();
        x.history.clear();
        x.history_on = false;
    }
}

void set_exchange_op_history(BlockGroup& g, bool on) {
    XState& x = BlockGroupTestAccess::impl(g).xs;
    x.history.clear();
    x.history_on = on;
    if (on) x.log_on = true;
}

const std::vector<std::vector<ExchangeOp>>& exchange_op_history(const BlockGroup& g) { return BlockGroupTestAccess::impl(g).xs.history; }

std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::byte>> pack_only(BlockGroup& g, std::span<const std::string> names_in, const std::vector<std::pair<std::string, std::uint32_t>>& parity, bool finalisation) {
    auto& m = BlockGroupTestAccess::impl(g);
    m.usable();
    const std::vector<std::string> names(names_in.begin(), names_in.end());
    const std::size_t nb = m.drivers.size();
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::byte>> out;
    const auto read_all = [&](std::uint32_t b, backend::Buffer& buf, std::uint64_t bytes) {
        std::vector<std::byte> host(static_cast<std::size_t>(bytes));
        if (bytes > 0) m.drivers[b]->queue().read(buf, 0, bytes, host.data()).wait();
        return host;
    };
    const auto sections_of = [](const std::vector<std::byte>& host, std::uint64_t base, const model::MessageLayout& layout) {
        std::vector<std::byte> v;
        for (const model::Section& s : layout.sections) {
            const auto first = host.begin() + static_cast<std::ptrdiff_t>(base + s.offset);
            v.insert(v.end(), first, first + static_cast<std::ptrdiff_t>(s.bytes));
        }
        return v;
    };

    if (m.cfg.exchange_path == ExchangePath::per_message) {
        const std::uint64_t wg = std::max<std::uint32_t>(m.cfg.driver.work_group, 1);
        const auto parity_of = [&](const std::string& set) {
            for (const auto& p : parity)
                if (p.first == set) return p.second;
            internal("the exchange record has no parity for set '" + set + "'");
        };
        struct Sent {
            std::uint32_t b = 0, code = 0;
            model::MessageLayout layout;
        };
        std::vector<Sent> sent;
        for (std::uint32_t b = 0; b < nb; ++b)
            for (const domain::Offset& o : m.part->offsets(b)) {
                const std::uint32_t code = static_cast<std::uint32_t>(domain::offset_code(o));
                if (!m.links[b][code]) continue;
                ExchangeLink& link = *m.links[b][code];
                model::MessageLayout layout = model::message_layout(m.built[b]->registry, m.built[b]->config, names, o);
                if (layout.bytes == 0) continue;
                for (const model::Section& sec : layout.sections) {
                    if (m.fault_skips(sec, o, finalisation)) continue;
                    backend::Kernel& k = m.drivers[b]->kernel("xpack_" + sec.name);
                    k.set("msg", *link.send);
                    k.set("msg_off", static_cast<std::uint64_t>(sec.offset));
                    k.set("code", code);
                    if (sec.mode == model::HaloMode::ddf) k.set("parity_" + sec.name, parity_of(sec.name));
                    backend::Launch l;
                    l.dims = 1;
                    l.local = {static_cast<std::uint32_t>(wg), 1, 1};
                    l.global = {(sec.entries + wg - 1) / wg * wg, 1, 1};
                    (void)m.drivers[b]->queue().launch(k, l, {});
                }
                sent.push_back(Sent{b, code, std::move(layout)});
            }
        for (const auto& d : m.drivers) d->queue().finish();
        for (const Sent& s : sent) {
            const std::vector<std::byte> host = read_all(s.b, *m.links[s.b][s.code]->send, s.layout.bytes);
            out[{s.b, s.code}] = sections_of(host, 0, s.layout);
        }
        return out;
    }

    if (!m.xs.built) return out;
    const XPoint& pt = m.tables_for(names, finalisation);
    const std::vector<std::uint32_t> par = m.merged_parities(names, parity);
    for (const auto& d : m.drivers) d->queue().finish();
    for (std::size_t b = 0; b < nb; ++b) {
        m.xs.readers[b].clear();
        m.xs.reader_blocks[b].clear();
    }
    for (std::uint32_t b = 0; b < nb; ++b) {
        const XPoint::Block& pb = pt.blocks[b];
        if (pb.p_hi > pb.p_lo) (void)m.launch_merged(b, true, pb, pb.p_lo, pb.p_hi, pb.p_items, par, {});
    }
    for (const auto& d : m.drivers) d->queue().finish();
    for (std::uint32_t b = 0; b < nb; ++b) {
        const XPoint::Block& pb = pt.blocks[b];
        if (pb.msgs.empty()) continue;
        const std::uint64_t end = pb.msgs.back().base + pb.msgs.back().layout.bytes;
        const std::vector<std::byte> host = read_all(b, *m.xs.send[b], end);
        for (const XPoint::Msg& msg : pb.msgs) out[{b, msg.code}] = sections_of(host, msg.base, msg.layout);
    }
    return out;
}

}
