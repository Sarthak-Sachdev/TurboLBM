#include "model/assembler/locals.hpp"

#include <algorithm>

#include "base/error.hpp"
#include "model/assembler/stage.hpp"

namespace turbolbm::model {

namespace {

std::vector<LocalMember> member_list(bool hydro, const std::string& q, const std::vector<std::string>& scalar_moments) {
    std::vector<LocalMember> v;
    v.push_back({"update", "bool update", 1, {1}});
    v.push_back({"pop", "float pop[" + q + "]", 2, {2, 3, 10, 11}});
    if (hydro) {
        v.push_back({"rho_w", "float rho_w", 3, {3}});
        v.push_back({"rho", "float rho", 4, {4}});
        v.push_back({"j", "float j[3]", 4, {4}});
        v.push_back({"u", "float u[3]", 4, {4, 6}});
        v.push_back({"prescribed", "bool prescribed", 4, {4}});
        if (std::find(scalar_moments.begin(), scalar_moments.end(), "p") != scalar_moments.end()) v.push_back({"p", "float p", 4, {4}});
        v.push_back({"feq", "float feq[" + q + "]", 7, {7}});
        v.push_back({"omega", "float omega", 9, {9}});
    } else {
        v.push_back({"feq", "float feq[" + q + "]", 7, {7}});
        v.push_back({"omega", "float omega", 9, {9}});
        for (const std::string& m : scalar_moments) v.push_back({m, "float " + m, 4, {4}});
    }
    return v;
}

}

std::vector<LocalMember> local_members(const SetPlan& sp, const std::vector<std::string>& scalar_moments) {
    return member_list(sp.hydro, std::to_string(sp.lat->q), scalar_moments);
}

bool is_array_local(const std::string& name) {
    for (const LocalMember& m : member_list(true, "1", {}))
        if (m.name == name) return m.decl.find('[') != std::string::npos;
    return false;
}

namespace {

constexpr const char* kReq = "ARCH-11";

[[noreturn]] void forbidden(const PlacedFragment& pf, const Access& a, const std::string& detail) {
    throw AssemblyError(ErrorCode::E_LOCAL_FORBIDDEN, kReq, pf.module->name, a.pos,
                        "fragment '" + pf.decl->id + "' (stage " + stage_label(pf.decl->stage) + "), '" + a.text + "': " + detail);
}

bool writes_key(const FragmentDecl& d, const Access& r) {
    return std::any_of(d.writes.begin(), d.writes.end(), [&](const Access& w) {
        return w.kind == r.kind && w.set == r.set && w.name == r.name;
    });
}

struct KernelCheck {
    const ProgramPlan& plan;
    const KernelPlan& kp;
    std::map<std::string, std::vector<LocalMember>> members;
    std::set<std::string> written;

    static std::string key(const Access& a) { return a.kind == Access::Kind::force ? "F" : a.set + "." + a.name; }

    const LocalMember* member(const PlacedFragment& pf, const Access& a) {
        const auto it = members.find(a.set);
        if (it == members.end()) {
            const bool declared = plan.sets.count(a.set) != 0;
            throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, kReq, pf.module->name, a.pos,
                                "fragment '" + pf.decl->id + "' declares '" + a.text + "', but " +
                                    (declared ? "set '" + a.set + "' is not part of instance '" + kp.instance + "'"
                                              : "no enabled module declares a set '" + a.set + "'"));
        }
        for (const LocalMember& m : it->second)
            if (m.name == a.name) return &m;
        forbidden(pf, a, "'" + a.name + "' is not a local of set " + a.set);
    }

    bool reads_scalar_moment(const PlacedFragment& pf, const Access& a) const {
        if (pf.decl->stage != Stage::force) return false;
        const auto sp = plan.sets.find(a.set);
        const auto ms = members.find(a.set);
        if (sp == plan.sets.end() || sp->second.hydro || ms == members.end() || lattice_kind(*sp->second.lat) != LatticeKind::scalar) return false;
        return plan.registry.fields.find(a.name) != nullptr &&
               std::any_of(ms->second.begin(), ms->second.end(), [&](const LocalMember& m) { return m.name == a.name && m.write_stages == std::vector<int>{4} && m.name != "update" && m.name != "pop" && m.name != "feq" && m.name != "omega"; });
    }

    void read(const PlacedFragment& pf, const Access& a) {
        const int st = static_cast<int>(pf.decl->stage);
        switch (a.kind) {
            case Access::Kind::local: {
                if (pf.decl->set.empty() && !reads_scalar_moment(pf, a))
                    forbidden(pf, a, "a fragment without a set may not touch a set's locals (a force fragment may read the moment of a scalar set)");
                const LocalMember* m = member(pf, a);
                const bool self = writes_key(*pf.decl, a);
                if (a.name == "u" && plan.sets.at(a.set).hydro) {
                    if (st < 6 && !self) forbidden(pf, a, "u is readable from the velocity stage on");
                    if (st >= 6 && !written.count(key(a)) && !self) forbidden(pf, a, "u is read before a fragment that writes it");
                    break;
                }
                const bool init = m->name == "update" || m->name == "prescribed" || (m->name == "pop" && st > 2);
                if (!init && !self && !written.count(key(a))) forbidden(pf, a, "read before any placed fragment writes it");
                break;
            }
            case Access::Kind::force:
                if (!kp.force) forbidden(pf, a, "F is not declared in this kernel (no fragment writes it)");
                break;
            case Access::Kind::nb:
                if (st < 2) forbidden(pf, a, "nb is readable from stage 2 on");
                break;
            case Access::Kind::celltype_out:
                if (pf.decl->stage != Stage::outgoing) forbidden(pf, a, "celltype_out is readable in stage outgoing only");
                break;
            default: break;
        }
    }

    void write(const PlacedFragment& pf, const Access& a) {
        const int st = static_cast<int>(pf.decl->stage);
        switch (a.kind) {
            case Access::Kind::local: {
                if (pf.decl->set != a.set)
                    forbidden(pf, a, pf.decl->set.empty() ? "a fragment without a set may not touch a set's locals"
                                                          : "a fragment of set " + pf.decl->set + " writes only that set's locals");
                const LocalMember* m = member(pf, a);
                if (std::find(m->write_stages.begin(), m->write_stages.end(), st) == m->write_stages.end())
                    forbidden(pf, a, std::string("stage ") + stage_label(pf.decl->stage) + " may not write it");
                break;
            }
            case Access::Kind::force:
                if (st != 5) forbidden(pf, a, "F is written in the force stage only");
                break;
            case Access::Kind::param: forbidden(pf, a, "parameters are read only");
            case Access::Kind::celltype: forbidden(pf, a, "celltype is read only");
            case Access::Kind::nb: forbidden(pf, a, "nb is read only");
            case Access::Kind::celltype_out:
                if (pf.decl->stage != Stage::outgoing) forbidden(pf, a, "celltype_out is written in stage outgoing only");
                break;
            default: break;
        }
    }
};

KernelCheck make_check(const ProgramPlan& plan, const KernelPlan& kp, const PlanExtra& x) {
    KernelCheck c{plan, kp, {}, {}};
    for (const std::string& s : kp.sets) {
        const auto sm = x.scalar_moments.find(s);
        c.members[s] = local_members(plan.sets.at(s), sm == x.scalar_moments.end() ? std::vector<std::string>{} : sm->second);
    }
    return c;
}

}

void check_write_rules(const ProgramPlan& plan, const PlanExtra& x) {
    for (const KernelPlan& kp : plan.kernels) {
        KernelCheck c = make_check(plan, kp, x);
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments)
                    for (const Access& a : pf.decl->writes) c.write(pf, a);
    }
}

void check_locals(const ProgramPlan& plan, const PlanExtra& x) {
    for (const KernelPlan& kp : plan.kernels) {
        KernelCheck c = make_check(plan, kp, x);
        for (const auto& groups : kp.stages) {
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments) {
                    for (const Access& a : pf.decl->reads) c.read(pf, a);
                    for (const Access& a : pf.decl->writes)
                        if (a.kind == Access::Kind::local || a.kind == Access::Kind::force) c.written.insert(KernelCheck::key(a));
                }
        }
    }

    for (const std::string& s : x.used_sets) {
        if (!plan.sets.at(s).hydro) continue;
        const PlacedFragment* first = nullptr;
        for (const KernelPlan& kp : plan.kernels) {
            if (std::find(kp.sets.begin(), kp.sets.end(), s) == kp.sets.end() || kp.rule.last < Stage::equilibrium) continue;
            for (const StageGroup& g : kp.stages[static_cast<int>(Stage::equilibrium) - 1])
                if (g.set == s)
                    for (const PlacedFragment& pf : g.fragments) {
                        if (first == nullptr) first = &pf;
                        else if (pf.decl != first->decl)
                            throw AssemblyError(ErrorCode::E_PROVIDER_COUNT, "ARCH-46", pf.module->name, pf.decl->pos,
                                                "kernel " + kp.name + " uses fragment '" + pf.decl->id + "' for the equilibrium of set " + s +
                                                    ", other kernels use '" + first->decl->id + "'; " + s + "_feq_from_moments needs one");
                        for (const Access& a : pf.decl->reads)
                            if (!(a.kind == Access::Kind::local && a.set == s && (a.name == "rho" || a.name == "u" || a.name == "p")))
                                throw AssemblyError(ErrorCode::E_LOCAL_FORBIDDEN, "ARCH-46", pf.module->name, a.pos,
                                                    "fragment '" + pf.decl->id + "' is also the body of " + s +
                                                        "_feq_from_moments and may read only " + s + ".rho, " + s + ".u and " + s + ".p, not '" + a.text + "'");
                    }
        }
    }
}

}
