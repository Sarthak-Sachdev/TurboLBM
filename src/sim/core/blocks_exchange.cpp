#include <algorithm>

#include "base/error.hpp"
#include "sim/core/blocks_impl.hpp"

namespace turbolbm::sim {

std::vector<std::string> distinct_names(const std::vector<ExchangePart>& parts) {
    std::vector<std::string> names;
    for (const ExchangePart& p : parts)
        if (std::find(names.begin(), names.end(), p.field) == names.end()) names.push_back(p.field);
    return names;
}

domain::Offset negate(const domain::Offset& o) { return {-o[0], -o[1], -o[2]}; }

bool has_sum(const std::vector<ExchangePart>& parts) {
    return std::any_of(parts.begin(), parts.end(), [](const ExchangePart& p) { return p.mode == model::HaloMode::sum; });
}

[[noreturn]] void internal(const std::string& what) { throw Error(ErrorKind::Internal, "block group: " + what); }

namespace {

int nonzero(const domain::Offset& o) { return (o[0] != 0 ? 1 : 0) + (o[1] != 0 ? 1 : 0) + (o[2] != 0 ? 1 : 0); }

bool same_parts(const std::vector<ExchangePart>& a, const std::vector<ExchangePart>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].field != b[i].field || a[i].part != b[i].part || a[i].mode != b[i].mode) return false;
    return true;
}

}

void BlockGroup::Impl::build_links() {
    std::vector<std::vector<std::string>> candidates;
    const auto add_records = [&](const std::vector<ScheduledPass>& passes) {
        for (const ScheduledPass& p : passes)
            if (p.role == PassRole::exchange && p.name != kParticleExchange) candidates.push_back(distinct_names(p.exchange));
    };
    add_records(schedule.setup);
    for (const StepClass& c : schedule.steps) add_records(c.passes);
    std::vector<std::string> all_sets;
    for (const model::FieldSpec& f : built[0]->registry.fields.fields())
        if (f.kind == model::FieldKind::ddf) all_sets.push_back(f.name);
    candidates.push_back(all_sets);

    const std::size_t nb = drivers.size();
    links.clear();
    links.resize(nb);
    for (std::uint32_t b = 0; b < nb; ++b) {
        for (const domain::Offset& o : part->offsets(b)) {
            const std::optional<std::uint32_t> n = part->neighbour(b, o);
            if (!n) continue;
            std::uint64_t cap = 0;
            for (const std::vector<std::string>& names : candidates) cap = std::max(cap, model::message_layout(built[b]->registry, built[b]->config, names, o).bytes);
            if (cap == 0) continue;
            ExchangeLink link;
            link.neighbour = *n;
            link.capacity = cap;
            backend::BufferDesc d;
            d.bytes = cap;
            backend::Device& dev = *devices[part->blocks()[b].device];
            link.send = dev.allocate(d);
            link.recv = dev.allocate(d);
            link.stage = std::make_unique<domain::HostStaged>(cap);
            links[b][static_cast<std::size_t>(domain::offset_code(o))] = std::move(link);
        }
    }
}

void BlockGroup::Impl::flush_host_writes() {
    if (host_dirty.empty()) return;
    std::vector<ExchangePart> parts;
    for (const std::string& f : host_dirty) parts.push_back(ExchangePart{f, "", model::HaloMode::read});
    host_dirty.clear();
    exchange(parts, {}, false);
}

void BlockGroup::Impl::run_record(std::string_view record) {
    const bool finalisation = record == "setup";
    if (finalisation) host_dirty.clear();
    else flush_host_writes();
    for (;;) {
        std::vector<Segment> segs;
        segs.reserve(drivers.size());
        for (const auto& d : drivers) segs.push_back(d->next_segment(record));
        const Segment& s0 = segs[0];
        for (std::size_t b = 1; b < segs.size(); ++b) {
            const Segment& s = segs[b];
            const bool same = (s.exchange == nullptr) == (s0.exchange == nullptr) && s.t == s0.t && s.parity == s0.parity &&
                              (s0.exchange == nullptr || (s.exchange->name == s0.exchange->name && same_parts(s.exchange->exchange, s0.exchange->exchange)));
            if (!same) internal("block " + std::to_string(b) + " returned another exchange record than block 0 in '" + std::string(record) + "'");
        }
        if (s0.exchange == nullptr) return;
        if (s0.exchange->name == kParticleExchange) particle_exchange();
        else exchange(s0.exchange->exchange, s0.parity, finalisation);
    }
}

void BlockGroup::Impl::full_ddf_exchange() {
    std::vector<ExchangePart> parts;
    std::vector<std::pair<std::string, std::uint32_t>> parity;
    for (const model::FieldSpec& f : built[0]->registry.fields.fields())
        if (f.kind == model::FieldKind::ddf) {
            parts.push_back(ExchangePart{f.name, "", model::HaloMode::ddf});
            parity.emplace_back(f.name, drivers[0]->next_parity(f.name));
        }
    exchange(parts, parity, false);
}

void BlockGroup::Impl::exchange(const std::vector<ExchangePart>& parts, const std::vector<std::pair<std::string, std::uint32_t>>& parity, bool finalisation) {
    if (cfg.exchange_path == ExchangePath::per_message || has_sum(parts)) exchange_per_message(parts, parity, finalisation);
    else exchange_merged(parts, parity, finalisation);
}

void BlockGroup::Impl::exchange_per_message(const std::vector<ExchangePart>& parts, const std::vector<std::pair<std::string, std::uint32_t>>& parity, bool finalisation) {
    const std::vector<std::string> names = distinct_names(parts);
    const std::size_t nb = drivers.size();
    const std::uint64_t wg = std::max<std::uint32_t>(cfg.driver.work_group, 1);

    const auto parity_of = [&](const std::string& set) {
        for (const auto& p : parity)
            if (p.first == set) return p.second;
        internal("the exchange record has no parity for set '" + set + "'");
    };
    std::vector<char> packed(names.size(), 0);
    const auto skipped = [&](const model::Section& sec, const domain::Offset& o) {
        if (cfg.fault == ExchangeFault::faces_only && sec.mode == model::HaloMode::ddf && nonzero(o) > 1) return true;
        if (cfg.fault == ExchangeFault::no_prepared_moments && finalisation && (sec.name == "rho" || sec.name == "u")) return true;
        if (cfg.fault == ExchangeFault::g_limited_faces && sec.mode == model::HaloMode::ddf && sec.name != first_set && !(o[0] == 1 && o[1] == 0 && o[2] == 0)) return true;
        return false;
    };
    const auto launch = [&](std::size_t b, bool pack, const model::Section& sec, std::uint32_t code, backend::Buffer& msg, backend::Deps deps) {
        backend::Kernel& k = drivers[b]->kernel(std::string(pack ? "xpack_" : "xunpack_") + sec.name);
        k.set("msg", msg);
        k.set("msg_off", static_cast<std::uint64_t>(sec.offset));
        k.set("code", code);
        if (sec.mode == model::HaloMode::ddf) k.set("parity_" + sec.name, parity_of(sec.name));
        backend::Launch l;
        l.dims = 1;
        l.local = {static_cast<std::uint32_t>(wg), 1, 1};
        l.global = {(sec.entries + wg - 1) / wg * wg, 1, 1};
        return drivers[b]->queue().launch(k, l, deps);
    };

    struct Sent {
        std::uint32_t code = 0;
        domain::Offset o{};
        model::MessageLayout layout;
    };
    std::vector<std::vector<Sent>> sent(nb);
    std::vector<backend::Event> reads;
    for (std::uint32_t b = 0; b < nb; ++b) {
        for (const domain::Offset& o : part->offsets(b)) {
            const std::uint32_t code = static_cast<std::uint32_t>(domain::offset_code(o));
            if (!links[b][code]) continue;
            ExchangeLink& link = *links[b][code];
            model::MessageLayout layout = model::message_layout(built[b]->registry, built[b]->config, names, o);
            if (layout.bytes == 0) continue;
            if (layout.bytes > link.capacity) internal("block " + std::to_string(b) + " offset " + std::to_string(code) + ": a message of " + std::to_string(layout.bytes) + " bytes exceeds the buffer of " + std::to_string(link.capacity));
            std::vector<backend::Event> packs;
            for (const model::Section& sec : layout.sections)
                if (!skipped(sec, o)) {
                    packs.push_back(launch(b, true, sec, code, *link.send, {}));
                    for (std::size_t j = 0; j < names.size(); ++j)
                        if (names[j] == sec.name) packed[j] = 1;
                }
            reads.push_back(link.stage->stage(drivers[b]->queue(), *link.send, layout.bytes, packs));
            ++counters[b].messages;
            counters[b].bytes += layout.bytes;
            sent[b].push_back(Sent{code, o, std::move(layout)});
        }
        ++counters[b].points;
    }
    for (const auto& d : drivers) d->queue().flush();
    for (backend::Event& ev : reads) ev.wait();

    for (std::size_t j = 0; j < names.size(); ++j)
        if (packed[j] != 0) ++field_points[field_index.at(names[j])];
    std::vector<backend::Event> delivered;
    for (std::uint32_t x = 0; x < nb; ++x) {
        for (const Sent& s : sent[x]) {
            const ExchangeLink& link = *links[x][s.code];
            const std::uint32_t y = link.neighbour;
            const domain::Offset mo = negate(s.o);
            const std::uint32_t rcode = static_cast<std::uint32_t>(domain::offset_code(mo));
            if (!links[y][rcode]) internal("block " + std::to_string(y) + " has no buffer for offset " + std::to_string(rcode) + ", the offset of the messages of block " + std::to_string(x));
            ExchangeLink& rlink = *links[y][rcode];
            const model::MessageLayout rl = model::message_layout(built[y]->registry, built[y]->config, names, mo);
            bool equal = rl.bytes == s.layout.bytes && rl.sections.size() == s.layout.sections.size();
            for (std::size_t i = 0; equal && i < rl.sections.size(); ++i)
                equal = rl.sections[i].name == s.layout.sections[i].name && rl.sections[i].entries == s.layout.sections[i].entries && rl.sections[i].offset == s.layout.sections[i].offset;
            if (!equal)
                internal("the message of block " + std::to_string(x) + " at offset " + std::to_string(s.code) + " (" + std::to_string(s.layout.bytes) + " bytes) does not match the unpack of block " + std::to_string(y) +
                         " at offset " + std::to_string(rcode) + " (" + std::to_string(rl.bytes) + " bytes)");
            const backend::Event ev = link.stage->deliver(drivers[y]->queue(), *rlink.recv, s.layout.bytes);
            delivered.push_back(ev);
            for (const model::Section& sec : rl.sections)
                if (!skipped(sec, s.o)) (void)launch(y, false, sec, rcode, *rlink.recv, std::span<const backend::Event>(&delivered.back(), 1));
        }
    }
    for (const auto& d : drivers) d->queue().flush();
    for (backend::Event& ev : delivered) ev.wait();
    for (const auto& d : drivers) d->queue().flush();
}

}
