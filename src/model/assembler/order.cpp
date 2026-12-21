#include "model/assembler/order.hpp"

#include <algorithm>

#include "model/assembler/stage.hpp"

namespace turbolbm::model {

namespace {

std::string write_key(const Access& a) {
    switch (a.kind) {
        case Access::Kind::local: return a.set + "." + a.name;
        case Access::Kind::force: return "F";
        case Access::Kind::param: return "P." + a.name;
        case Access::Kind::field: return "field:" + a.name + ":" + a.part;
        case Access::Kind::celltype_out: return "celltype_out:" + a.part;
        default: return a.text;
    }
}

void check_names(const ModuleRegistry& reg, const ProgramPlan& plan, const PlanExtra& x) {
    std::set<std::string> ids;
    for (const std::string& n : reg.names())
        for (const FragmentDecl& f : reg.find(n)->fragments) ids.insert(f.id);
    for (int st = 1; st <= 12; ++st)
        for (const FragmentDecl* d : plan.active.fragments(static_cast<Stage>(st))) {
            const Module& m = *x.owner.at(d);
            for (const auto* list : {&d->after, &d->before})
                for (const std::string& n : *list)
                    if (reg.find(n) == nullptr && ids.count(n) == 0)
                        throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-12", m.name, d->pos,
                                            "fragment '" + d->id + "' (stage " + stage_label(d->stage) + ") orders itself against '" +
                                                n + "', which is neither a module nor a fragment known to the registry");
        }
}

std::string describe(Stage st, const std::string& set) {
    return std::string("stage ") + stage_label(st) + (set.empty() ? ", shared group" : ", set " + set);
}

void order_group(const ProgramPlan& plan, Stage st, StageGroup& group) {
    const std::size_t n = group.fragments.size();
    if (n == 0) return;
    std::vector<std::vector<bool>> edge(n, std::vector<bool>(n, false));
    const auto matches = [&](std::size_t j, const std::string& name) {
        return group.fragments[j].decl->id == name || group.fragments[j].module->name == name;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const FragmentDecl& d = *group.fragments[i].decl;
        for (std::size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            for (const std::string& name : d.after)
                if (matches(j, name)) edge[j][i] = true;
            for (const std::string& name : d.before)
                if (matches(j, name)) edge[i][j] = true;
        }
    }
    if (st == Stage::velocity && !group.set.empty() && plan.sets.at(group.set).hydro) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!provides_velocity(*group.fragments[i].module, group.set)) continue;
            for (std::size_t j = 0; j < n; ++j)
                if (!provides_velocity(*group.fragments[j].module, group.set)) edge[i][j] = true;
        }
    }

    std::vector<bool> placed(n, false);
    std::vector<PlacedFragment> out;
    for (std::size_t round = 0; round < n; ++round) {
        std::size_t pick = n;
        for (std::size_t i = 0; i < n && pick == n; ++i) {
            if (placed[i]) continue;
            bool ready = true;
            for (std::size_t j = 0; j < n; ++j)
                if (!placed[j] && edge[j][i]) { ready = false; break; }
            if (ready) pick = i;
        }
        if (pick == n) {
            std::vector<bool> alive(n, false);
            for (std::size_t i = 0; i < n; ++i) alive[i] = !placed[i];
            for (bool changed = true; changed;) {
                changed = false;
                for (std::size_t i = 0; i < n; ++i) {
                    if (!alive[i]) continue;
                    bool has_out = false, has_in = false;
                    for (std::size_t j = 0; j < n; ++j)
                        if (alive[j]) {
                            has_out = has_out || edge[i][j];
                            has_in = has_in || edge[j][i];
                        }
                    if (!has_out || !has_in) { alive[i] = false; changed = true; }
                }
            }
            std::string ids;
            const PlacedFragment* first = nullptr;
            for (std::size_t i = 0; i < n; ++i)
                if (alive[i]) {
                    ids += (ids.empty() ? "" : ", ") + group.fragments[i].decl->id;
                    if (first == nullptr) first = &group.fragments[i];
                }
            if (first == nullptr) first = &group.fragments[0];
            throw AssemblyError(ErrorCode::E_ORDER_CYCLE, "ARCH-12", first->module->name, first->decl->pos,
                                describe(st, group.set) + ": ordering cycle among " + ids);
        }
        placed[pick] = true;
        out.push_back(group.fragments[pick]);
    }

    std::vector<std::vector<bool>> reach = edge;
    for (std::size_t k = 0; k < n; ++k)
        for (std::size_t i = 0; i < n; ++i)
            if (reach[i][k])
                for (std::size_t j = 0; j < n; ++j)
                    if (reach[k][j]) reach[i][j] = true;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j) {
            if (reach[i][j] || reach[j][i]) continue;
            for (const Access& a : group.fragments[i].decl->writes)
                for (const Access& b : group.fragments[j].decl->writes)
                    if (write_key(a) == write_key(b))
                        throw AssemblyError(ErrorCode::E_ORDER_AMBIGUOUS, "ARCH-12", group.fragments[j].module->name,
                                            group.fragments[j].decl->pos,
                                            describe(st, group.set) + ": fragments '" + group.fragments[i].decl->id + "' and '" +
                                                group.fragments[j].decl->id + "' are not ordered and both write " + write_key(a));
        }
    group.fragments = std::move(out);
}

void check_cross_group(Stage st, const std::vector<StageGroup>& groups) {
    for (std::size_t gi = 0; gi < groups.size(); ++gi)
        for (const PlacedFragment& x : groups[gi].fragments)
            for (std::size_t gj = 0; gj < groups.size(); ++gj) {
                if (gj == gi) continue;
                for (const PlacedFragment& n : groups[gj].fragments) {
                    const auto hit = [&](const std::string& name) { return n.decl->id == name || n.module->name == name; };
                    const bool after_bad = gj > gi && std::any_of(x.decl->after.begin(), x.decl->after.end(), hit);
                    const bool before_bad = gj < gi && std::any_of(x.decl->before.begin(), x.decl->before.end(), hit);
                    if (after_bad || before_bad)
                        throw AssemblyError(ErrorCode::E_ORDER_CYCLE, "ARCH-12", x.module->name, x.decl->pos,
                                            std::string("stage ") + stage_label(st) + ": '" + x.decl->id + "' (" +
                                                (groups[gi].set.empty() ? "shared group" : "set " + groups[gi].set) + ") must come " +
                                                (after_bad ? "after '" : "before '") + n.decl->id + "' (" +
                                                (groups[gj].set.empty() ? "shared group" : "set " + groups[gj].set) +
                                                "), which contradicts the group order: cycle among " + x.decl->id + ", " + n.decl->id);
                }
            }
}

}

void order_fragments(const ModuleRegistry& reg, ProgramPlan& plan, const PlanExtra& x) {
    check_names(reg, plan, x);
    for (KernelPlan& kp : plan.kernels)
        for (std::size_t s = 0; s < kp.stages.size(); ++s) {
            check_cross_group(static_cast<Stage>(s + 1), kp.stages[s]);
            for (StageGroup& g : kp.stages[s]) order_group(plan, static_cast<Stage>(s + 1), g);
        }
}

}
