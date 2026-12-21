#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/scheduler/internal.hpp"

namespace turbolbm::sim {

namespace {

[[noreturn]] void fail(const std::string& what) { throw Error(ErrorKind::Configuration, what); }

const FieldNode* find_field(const ProgramGraph& g, const std::string& name) {
    for (const FieldNode& f : g.fields)
        if (f.name == name) return &f;
    return nullptr;
}

bool reads_derived(const ProgramGraph& g, const PassNode& p) {
    for (const std::string& t : p.reads_text) {
        const FieldNode* f = find_field(g, t.substr(0, t.find(':')));
        if (f != nullptr && f->derived) return true;
    }
    return false;
}

const PassNode* instance_node(const std::vector<PassNode>& nodes, model::Flavour fl) {
    for (const PassNode& n : nodes)
        if (n.flavour == fl) return &n;
    return nullptr;
}

std::optional<std::vector<const PassNode*>> step_sequence(const ProgramGraph& g, const std::vector<SeqItem>& order, model::Flavour fl) {
    std::vector<const PassNode*> seq;
    for (const SeqItem& it : order) {
        if (!it.instance) {
            seq.push_back(&g.passes[it.index]);
            continue;
        }
        const PassNode* n = instance_node(g.instances[it.index], fl);
        if (n == nullptr) return std::nullopt;
        seq.push_back(n);
    }
    return seq;
}

void add_neighbour_reads(const std::vector<const PassNode*>& seq, std::vector<PartUse>& out) {
    for (const PassNode* n : seq)
        for (const PartUse& r : n->reads)
            if (r.reach == Reach::neighbours) out.push_back(r);
}

std::vector<std::string> use_parts(const FieldNode& f, const std::string& part) {
    if (part.empty()) return f.parts;
    if (f.parts.size() == 1 && f.parts.front().empty()) return {""};
    return {part};
}

bool parts_meet(const FieldNode& f, const std::string& a, const std::string& b) {
    for (const std::string& x : use_parts(f, a))
        for (const std::string& y : use_parts(f, b))
            if (x == y) return true;
    return false;
}

std::vector<PartUse> prewrite_reads(const ProgramGraph& g, const std::vector<const PassNode*>& seq) {
    std::vector<PartUse> out;
    std::vector<PartUse> written;
    for (const PassNode* n : seq) {
        written.insert(written.end(), n->writes.begin(), n->writes.end());
        for (const PartUse& r : n->reads) {
            if (r.reach != Reach::neighbours) continue;
            const FieldNode* f = find_field(g, r.field);
            if (f == nullptr) continue;
            bool hit = false;
            for (const PartUse& w : written)
                if (w.field == r.field && parts_meet(*f, w.part, r.part)) hit = true;
            if (!hit) out.push_back(r);
        }
    }
    return out;
}

void drop_parts(const ProgramGraph& g, std::vector<ScheduledPass>& passes, const std::vector<std::string>& drop, std::vector<bool>& matched) {
    if (drop.empty()) return;
    std::vector<ScheduledPass> out;
    for (ScheduledPass& p : passes) {
        if (p.role != PassRole::exchange) {
            out.push_back(std::move(p));
            continue;
        }
        std::vector<ExchangePart> keep;
        for (const ExchangePart& e : p.exchange) {
            std::vector<ExchangePart> cur = {e};
            for (std::size_t i = 0; i < drop.size(); ++i) {
                const std::size_t c = drop[i].find(':');
                const std::string field = drop[i].substr(0, c);
                if (field != e.field) continue;
                if (c == std::string::npos) {
                    matched[i] = true;
                    cur.clear();
                    continue;
                }
                const std::string part = drop[i].substr(c + 1);
                std::vector<ExchangePart> next;
                for (const ExchangePart& x : cur) {
                    if (x.part == part) {
                        matched[i] = true;
                    } else if (x.part.empty() && x.mode == model::HaloMode::read) {
                        const FieldNode* f = find_field(g, x.field);
                        bool hit = false;
                        if (f != nullptr)
                            for (const std::string& fp : f->parts) hit |= fp == part;
                        if (hit) {
                            matched[i] = true;
                            for (const std::string& fp : f->parts)
                                if (fp != part) next.push_back({x.field, fp, x.mode});
                        } else {
                            next.push_back(x);
                        }
                    } else {
                        next.push_back(x);
                    }
                }
                cur = std::move(next);
            }
            keep.insert(keep.end(), cur.begin(), cur.end());
        }
        p.exchange = std::move(keep);
        if (!p.exchange.empty()) out.push_back(std::move(p));
    }
    passes = std::move(out);
}

}

Schedule make_schedule(const ProgramGraph& g, const ScheduleOptions& opt) {
    for (const std::string& h : opt.halo_fields) {
        const FieldNode* f = find_field(g, h);
        if (f == nullptr || !f->derived)
            fail("ARCH-19: consumer halo field '" + h + "' is not a derived field (a consumer reads rho, u or another derived field at neighbours)");
    }

    const std::vector<SeqItem> order = order_step(g);
    const std::vector<std::size_t> finalise = order_finalise(g);

    Schedule s;
    for (const std::string& set : g.sets) s.sets.push_back({set, 0});
    for (const SeqItem& it : order)
        if (!it.instance && reads_derived(g, g.passes[it.index])) s.pins.push_back(g.passes[it.index].name);

    struct ClassSpec {
        std::string name;
        model::Flavour flavour;
        bool halo;
        std::vector<const PassNode*> seq;
    };
    std::vector<ClassSpec> classes;
    const auto add_class = [&](const std::string& name, model::Flavour fl, bool halo) {
        if (auto seq = step_sequence(g, order, fl)) classes.push_back({name, fl, halo, std::move(*seq)});
    };
    if (s.pins.empty()) add_class("lean", model::Flavour::lean, false);
    add_class("writing", model::Flavour::writing, false);
    if (!opt.halo_fields.empty()) add_class("writing+halo", model::Flavour::writing, true);

    std::vector<const PassNode*> moments;
    for (const SeqItem& it : order)
        if (it.instance)
            if (const PassNode* n = instance_node(g.instances[it.index], model::Flavour::moments_only)) moments.push_back(n);

    const auto halo_reads = [&](bool halo) {
        std::vector<PartUse> r;
        if (halo)
            for (const std::string& h : opt.halo_fields) r.push_back({h, "", Reach::neighbours});
        return r;
    };
    const auto boundary_reads = [&](const ClassSpec& c) {
        std::vector<PartUse> r = halo_reads(c.halo);
        r.insert(r.end(), g.component_reads.begin(), g.component_reads.end());
        const std::vector<PartUse> pre = prewrite_reads(g, c.seq);
        r.insert(r.end(), pre.begin(), pre.end());
        return r;
    };

    std::vector<PartUse> later;
    for (const ClassSpec& c : classes) add_neighbour_reads(c.seq, later);
    add_neighbour_reads(moments, later);
    for (const PartUse& r : halo_reads(true)) later.push_back(r);
    for (const PartUse& r : g.component_reads) later.push_back(r);
    std::vector<const PassNode*> setup;
    for (const std::size_t i : finalise) setup.push_back(&g.passes[i]);
    setup.insert(setup.end(), moments.begin(), moments.end());
    Placed fin = place(g, setup, all_halo_parts(g), later);
    s.setup = std::move(fin.passes);

    DirtyParts dirty = fin.dirty;
    for (bool changed = true; changed;) {
        changed = false;
        const auto absorb = [&](const DirtyParts& d) {
            for (const auto& part : d) {
                if (dirty.insert(part).second) {
                    changed = true;
                    if (const auto n = d.narrow.find(part); n != d.narrow.end()) dirty.narrow[part] = n->second;
                    continue;
                }
                const auto have = dirty.narrow.find(part);
                if (have == dirty.narrow.end()) continue;
                const auto n = d.narrow.find(part);
                if (n == d.narrow.end()) {
                    dirty.narrow.erase(have);
                    changed = true;
                    continue;
                }
                for (const auto& c : n->second) {
                    const bool known = std::any_of(have->second.begin(), have->second.end(), [&](const auto& x) { return model::to_text(*x) == model::to_text(*c); });
                    if (!known) {
                        have->second.push_back(c);
                        changed = true;
                    }
                }
            }
        };
        for (const ClassSpec& c : classes) absorb(place(g, c.seq, dirty, boundary_reads(c)).dirty);
        if (!moments.empty()) absorb(place(g, moments, dirty, halo_reads(true)).dirty);
    }

    std::vector<bool> dropped(opt.test_drop.size(), false);
    for (ClassSpec& c : classes) {
        StepClass sc;
        sc.name = c.name;
        sc.flavour = c.flavour;
        sc.halo = c.halo;
        sc.passes = place(g, c.seq, dirty, boundary_reads(c)).passes;
        drop_parts(g, sc.passes, opt.test_drop, dropped);
        s.steps.push_back(std::move(sc));
    }
    for (std::size_t i = 0; i < dropped.size(); ++i)
        if (!dropped[i]) fail("test_drop entry '" + opt.test_drop[i] + "' matches no exchange record of any step class");
    if (!moments.empty()) s.moments = place(g, moments, dirty, halo_reads(true)).passes;
    return s;
}

}
