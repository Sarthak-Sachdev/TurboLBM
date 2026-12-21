#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/scheduler/internal.hpp"

namespace turbolbm::sim {

namespace {

[[noreturn]] void fail(const std::string& what) { throw Error(ErrorKind::Configuration, what); }

std::vector<std::string> parts_of(const FieldNode& f, const std::string& part) {
    if (part.empty()) return f.parts;
    if (f.parts.size() == 1 && f.parts.front().empty()) return {""};
    return {part};
}

bool loads(const SlotAccess& s) { return s.use == SlotUse::load || s.use == SlotUse::refile; }

class Placer {
public:
    Placer(const ProgramGraph& g, DirtyParts start, const std::vector<const PassNode*>& seq) : g_(g), dirty_(std::move(start)), seq_(seq) {
        for (const FieldNode& f : g.fields) has_lag_ = has_lag_ || f.lagrangian;
    }

    void node(const PassNode& n, std::size_t at) {
        at_ = at;
        check(n);
        if (!dirty_lag_.empty() && (reads_lagrangian(n) || n.domain.rfind("particles(", 0) == 0)) lag_exchange();
        std::set<std::string> loaded;
        for (const SlotAccess& s : n.slots)
            if (loads(s)) loaded.insert(s.set);
        exchange(n.reads, loaded, "the load by pass '" + n.name + "'");
        for (const std::string& s : loaded) pending_.erase(s);

        ScheduledPass p;
        p.name = n.name;
        if (n.generated) p.kernel = n.name;
        p.domain = n.domain;
        p.reads = n.reads_text;
        p.writes = n.writes_text;
        p.role = n.role;
        p.flavour = n.flavour;
        std::set<std::string> sets(n.sets.begin(), n.sets.end());
        for (const SlotAccess& s : n.slots) sets.insert(s.set);
        p.parity = parity(sets);
        out_.push_back(std::move(p));

        for (const PartUse& w : n.writes) {
            const FieldNode* f = field(w.field);
            if (f != nullptr && f->halo == model::HaloMode::read)
                for (const std::string& part : parts_of(*f, w.part)) dirty(*f, part, w.cls);
            if (f != nullptr && f->lagrangian && n.domain.rfind("particles(", 0) == 0) dirty_lag_.insert(f->name);
            if (f != nullptr && f->halo == model::HaloMode::sum && w.reach == Reach::neighbours) dirty_sum_.insert(f->name);
        }
        for (const SlotAccess& s : n.slots) {
            if (s.use == SlotUse::store || s.use == SlotUse::refile) dirty_sets_.insert(s.set);
            if (s.use == SlotUse::write_in) pending_[s.set] = n.name;
        }
        if (n.role == PassRole::fused) past_.insert(n.sets.begin(), n.sets.end());
    }

    void boundary(const std::vector<PartUse>& reads) {
        at_ = seq_.size();
        if (!dirty_lag_.empty()) lag_exchange();
        sum_exchange();
        exchange(reads, std::set<std::string>(g_.sets.begin(), g_.sets.end()), "the step boundary");
    }

    Placed take() { return Placed{std::move(out_), std::move(dirty_)}; }

private:
    const FieldNode* field(const std::string& name) const {
        for (const FieldNode& f : g_.fields)
            if (f.name == name) return &f;
        return nullptr;
    }

    void dirty(const FieldNode& f, const std::string& part, const std::shared_ptr<const model::CellClass>& cls) {
        const std::pair<std::string, std::string> key{f.name, part};
        const bool was = dirty_.count(key) != 0;
        dirty_.insert(key);
        if (!cls) {
            dirty_.narrow.erase(key);
            return;
        }
        if (was && dirty_.narrow.count(key) == 0) return;
        std::vector<std::shared_ptr<const model::CellClass>>& v = dirty_.narrow[key];
        const std::string text = model::to_text(*cls);
        for (const auto& c : v)
            if (model::to_text(*c) == text) return;
        v.push_back(cls);
    }

    bool concerns(const std::pair<std::string, std::string>& key, const std::shared_ptr<const model::CellClass>& cls) const {
        const auto it = dirty_.narrow.find(key);
        if (it == dirty_.narrow.end() || !cls) return true;
        for (const auto& w : it->second)
            if (model::overlap(*w, *cls, g_.layout)) return true;
        return false;
    }

    bool reads_lagrangian(const PassNode& n) const {
        for (const PartUse& r : n.reads) {
            if (r.reach != Reach::neighbours) continue;
            const FieldNode* f = field(r.field);
            if (f != nullptr && f->lagrangian) return true;
        }
        return false;
    }

    void lag_exchange() {
        ScheduledPass x;
        x.name = kParticleExchange;
        x.domain = "particles";
        x.role = PassRole::exchange;
        x.exchange.push_back({"particles", "", model::HaloMode::read});
        out_.push_back(std::move(x));
        dirty_lag_.clear();
    }

    void sum_exchange() {
        if (dirty_sum_.empty()) return;
        ScheduledPass x;
        x.name = "exchange";
        x.domain = "halo";
        x.role = PassRole::exchange;
        for (const FieldNode& f : g_.fields)
            if (dirty_sum_.count(f.name) != 0) x.exchange.push_back({f.name, "", model::HaloMode::sum});
        out_.push_back(std::move(x));
        dirty_sum_.clear();
    }

    bool touches_later(const std::string& set) const {
        for (std::size_t k = at_; k < seq_.size(); ++k)
            for (const SlotAccess& s : seq_[k]->slots)
                if (s.set == set) return true;
        return false;
    }

    void check(const PassNode& n) const {
        for (const PartUse& r : n.reads) {
            if (r.reach != Reach::neighbours) continue;
            const FieldNode* f = field(r.field);
            if (f == nullptr) fail("ARCH-20: pass '" + n.name + "' reads the unknown field '" + r.field + "' at neighbours");
            if (f->halo == model::HaloMode::none && !f->lagrangian)
                fail("ARCH-20: pass '" + n.name + "' reads field '" + r.field + "' at neighbours, but the field has no halo (halo mode none)");
        }
        for (const PartUse& w : n.writes) {
            if (w.reach != Reach::neighbours) continue;
            const FieldNode* f = field(w.field);
            if (f == nullptr || (f->halo != model::HaloMode::ddf && f->halo != model::HaloMode::sum))
                fail("ARCH-21: pass '" + n.name + "' writes field '" + w.field + "' at neighbours; only fields with halo mode ddf or sum may be written there");
        }
    }

    std::vector<ParityRef> parity(const std::set<std::string>& sets) const {
        std::vector<ParityRef> v;
        for (const std::string& s : g_.sets)
            if (sets.count(s) != 0) v.push_back({s, static_cast<std::uint8_t>(past_.count(s) != 0 ? 1 : 0)});
        return v;
    }

    void exchange(const std::vector<PartUse>& reads, const std::set<std::string>& loaded, const std::string& reader) {
        DirtyParts due;
        for (const PartUse& r : reads) {
            if (r.reach != Reach::neighbours) continue;
            const FieldNode* f = field(r.field);
            if (f == nullptr || f->halo != model::HaloMode::read) continue;
            for (const std::string& part : parts_of(*f, r.part))
                if (dirty_.count({f->name, part}) != 0 && concerns({f->name, part}, r.cls)) due.insert({f->name, part});
        }
        std::set<std::string> due_sets;
        for (const std::string& s : loaded)
            if (dirty_sets_.count(s) != 0) due_sets.insert(s);
        if (due.empty() && due_sets.empty()) return;
        std::set<std::string> joined;
        if (has_lag_)
            for (const std::string& s : dirty_sets_)
                if (due_sets.count(s) == 0 && pending_.count(s) == 0 && !touches_later(s)) joined.insert(s);

        for (const std::string& s : due_sets) {
            const auto w = pending_.find(s);
            if (w != pending_.end())
                fail("ARCH-20: pass '" + w->second + "' writes the incoming slots of '" + s + "' (write_in) and a ddf exchange of '" + s +
                     "' falls before " + reader + ", which would overwrite them");
        }

        ScheduledPass x;
        x.name = "exchange";
        x.domain = "halo";
        x.role = PassRole::exchange;
        due_sets.insert(joined.begin(), joined.end());
        for (const std::string& s : g_.sets)
            if (due_sets.count(s) != 0) x.exchange.push_back({s, "", model::HaloMode::ddf});
        for (const FieldNode& f : g_.fields) {
            std::vector<std::string> parts;
            for (const std::string& part : f.parts)
                if (due.count({f.name, part}) != 0) parts.push_back(part);
            if (parts.empty()) continue;
            if (parts.size() == f.parts.size()) x.exchange.push_back({f.name, "", f.halo});
            else
                for (const std::string& part : parts) x.exchange.push_back({f.name, part, f.halo});
        }
        x.parity = parity(due_sets);
        out_.push_back(std::move(x));
        for (const auto& d : due) {
            dirty_.erase(d);
            dirty_.narrow.erase(d);
        }
        for (const std::string& s : due_sets) dirty_sets_.erase(s);
    }

    const ProgramGraph& g_;
    DirtyParts dirty_;
    const std::vector<const PassNode*>& seq_;
    std::size_t at_ = 0;
    bool has_lag_ = false;
    std::set<std::string> dirty_lag_;
    std::set<std::string> dirty_sum_;
    std::set<std::string> dirty_sets_, past_;
    std::map<std::string, std::string> pending_;
    std::vector<ScheduledPass> out_;
};

}

DirtyParts all_halo_parts(const ProgramGraph& g) {
    DirtyParts d;
    for (const FieldNode& f : g.fields)
        if (f.halo == model::HaloMode::read)
            for (const std::string& part : f.parts) d.insert({f.name, part});
    return d;
}

Placed place(const ProgramGraph& g, const std::vector<const PassNode*>& sequence, DirtyParts start, const std::vector<PartUse>& boundary) {
    Placer p(g, std::move(start), sequence);
    for (std::size_t i = 0; i < sequence.size(); ++i) p.node(*sequence[i], i);
    p.boundary(boundary);
    return p.take();
}

}
