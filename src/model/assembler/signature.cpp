#include "model/assembler/signature.hpp"
#include "model/assembler/internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

#include "model/assembler/module_pass.hpp"
#include "model/assembler/params.hpp"

namespace turbolbm::model {

namespace {

std::string g9(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.9g", v);
    return buf;
}

struct Declared {
    const Module* module;
    const ParamDecl* decl;
};

std::map<std::string, Declared> declared_params(const ProgramPlan& plan) {
    std::map<std::string, Declared> out;
    for (const Module* m : plan.active.modules)
        for (const ParamDecl& p : m->params) {
            const auto it = out.find(p.name);
            if (it != out.end())
                throw AssemblyError(ErrorCode::E_CONFLICT, "ARCH-4", m->name, p.pos,
                                    "parameter '" + p.name + "' is declared by both '" + it->second.module->name + "' and '" + m->name + "'");
            out[p.name] = Declared{m, &p};
        }
    return out;
}

std::string kind_text(ParamType t) {
    switch (t) {
        case ParamType::f32: return "f32";
        case ParamType::i32: return "i32";
        case ParamType::vec3: return "vec3";
        case ParamType::f32_array: return "f32[n]";
    }
    return "";
}

}

ParamCache resolve_params(const ProgramPlan& plan) {
    const std::map<std::string, Declared> decl = declared_params(plan);
    const auto& cfgp = plan.config.params;
    for (const auto& [name, val] : cfgp) {
        const auto it = decl.find(name);
        if (it == decl.end())
            throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-4", "", SrcPos{},
                                "configured parameter '" + name + "' is declared by no enabled module");
        if (!val.v.empty() && val.v.size() != it->second.decl->len)
            throw AssemblyError(ErrorCode::E_MISSING_VALUE, "ARCH-4", it->second.module->name, it->second.decl->pos,
                                "parameter '" + name + "' (" + kind_text(it->second.decl->type) + ") needs " +
                                    std::to_string(it->second.decl->len) + " value(s), got " + std::to_string(val.v.size()));
        for (const double v : val.v) {
            const ParamDecl& pd = *it->second.decl;
            std::string why;
            if (!std::isfinite(v)) why = "is not finite";
            else if (pd.type == ParamType::i32 && (v != std::floor(v) || v < -2147483648.0 || v > 2147483647.0)) why = "is not an int32 value";
            else if (pd.type != ParamType::i32 && !std::isfinite(static_cast<float>(v))) why = "overflows float32";
            else if (const char* rv = range_violation(pd, v)) why = std::string(rv) + " [" + std::to_string((*pd.range)[0]) + ", " + std::to_string((*pd.range)[1]) + "] of module '" + it->second.module->name + "'";
            if (!why.empty())
                throw AssemblyError(ErrorCode::E_MANIFEST, "ARCH-16", it->second.module->name, pd.pos,
                                    "value " + std::to_string(v) + " of parameter '" + name + "' " + why);
        }
    }
    const bool two_d = std::any_of(plan.sets.begin(), plan.sets.end(), [](const auto& kv) { return kv.second.hydro && kv.second.lat->dim == 2; });
    if (two_d)
        for (const auto& [name, d] : decl) {
            if (!d.decl->force || d.decl->type != ParamType::vec3) continue;
            const auto u = cfgp.find(name);
            const std::vector<double>& v = (u != cfgp.end() && !u->second.v.empty()) ? u->second.v : d.decl->def;
            if (v.size() == 3 && v[2] != 0.0)
                throw Error(ErrorKind::Configuration, "CORE-10: parameter '" + name + "' of module '" + d.module->name + "' has z component " + g9(v[2]) +
                                                          " on a two-dimensional lattice");
        }
    std::set<std::string> read;
    for (const KernelPlan& kp : plan.kernels)
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments)
                    for (const Access& a : pf.decl->reads) {
                        if (a.kind != Access::Kind::param) continue;
                        if (decl.find(a.name) == decl.end())
                            throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-4", pf.module->name, a.pos,
                                                "fragment '" + pf.decl->id + "' reads parameter 'P." + a.name + "', which no enabled module declares");
                        read.insert(a.name);
                    }
    for (const TextPass& tp : text_passes(plan.active))
        for (const Access& a : tp.decl->reads) {
            if (a.kind != Access::Kind::param) continue;
            if (decl.find(a.name) == decl.end())
                throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-4", tp.module->name, a.pos,
                                    "pass '" + tp.decl->name + "' reads parameter 'P." + a.name + "', which no enabled module declares");
            read.insert(a.name);
        }
    ParamCache out;
    for (const std::string& name : read) {
        const Declared& d = decl.at(name);
        ParamState st;
        st.module = d.module->name;
        st.decl = *d.decl;
        const auto u = cfgp.find(name);
        const bool user = u != cfgp.end() && !u->second.v.empty();
        st.folded = u != cfgp.end() && u->second.fold;
        st.value = user ? u->second.v : d.decl->def;
        if (st.value.empty())
            throw AssemblyError(ErrorCode::E_MISSING_VALUE, "ARCH-4", st.module, d.decl->pos,
                                "parameter '" + name + "' has neither a default nor a user value");
        out.emplace(name, std::move(st));
    }
    return out;
}

void check_fields(const ProgramPlan& plan) {
    for (const KernelPlan& kp : plan.kernels)
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments)
                    for (const auto* list : {&pf.decl->reads, &pf.decl->writes})
                        for (const Access& a : *list)
                            if (a.kind == Access::Kind::field && plan.registry.fields.find(a.name) == nullptr)
                                throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-4", pf.module->name, a.pos,
                                                    "fragment '" + pf.decl->id + "' accesses field '" + a.name + "', which no enabled module declares");
    for (const std::string& o : plan.config.derived_outputs) {
        if (plan.registry.fields.find(o) == nullptr)
            throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-4", "", SrcPos{}, "derived output '" + o + "' names no declared field");
        if (o != "rho" && o != "u" && !is_scalar_moment_field(plan, o))
            throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-19", "", SrcPos{},
                                "derived output '" + o + "' is not available; the derived outputs are rho, u and the moment field of a scalar set (the thermal T)");
    }
}

std::string folded_literal(const ParamState& s, std::size_t component) {
    const double v = s.value.at(component);
    if (s.decl.type == ParamType::i32) return std::to_string(static_cast<long long>(v));
    return float_literal(static_cast<float>(v));
}

KernelInfo make_signature(const KernelPlan& kp, const ProgramPlan& plan, const IndexEmitter& index, const ParamCache& params) {
    KernelInfo info;
    info.name = kp.name;
    info.instance = kp.instance;
    info.flavour = kp.flavour;
    info.shape = plan.config.shape;
    info.domain = plan.config.block.owned;

    for (const std::string& s : kp.sets) {
        const SetPlan& sp = plan.sets.at(s);
        const SetContext ctx{*sp.decl, *sp.lat, sp.storage, plan.config.wall, index, plan.registry.celltypes, plan.config.block};
        for (KernelArg& a : sp.streaming->buffer_args(ctx)) {
            if (kp.rule.populations_const && a.type == ArgType::buffer) a.type = ArgType::buffer_const;
            info.args.push_back(std::move(a));
        }
    }

    const auto field_arg = [&](const std::string& name, Elem elem, bool written) {
        KernelArg a;
        a.name = "fld_" + name;
        a.type = written ? ArgType::buffer : ArgType::buffer_const;
        a.elem = elem;
        a.src.kind = ArgSource::Kind::field;
        a.src.name = name;
        info.args.push_back(std::move(a));
    };
    bool writes_celltype = false;
    for (const auto& groups : kp.stages)
        for (const StageGroup& g : groups)
            for (const PlacedFragment& pf : g.fragments)
                for (const Access& a : pf.decl->writes) writes_celltype = writes_celltype || a.kind == Access::Kind::celltype_out;
    field_arg("celltype", plan.registry.celltypes.elem(), writes_celltype);
    for (const std::string& f : kp.fields) {
        const FieldSpec* fs = plan.registry.fields.find(f);
        field_arg(f, fs != nullptr ? fs->elem : Elem::f32, kp.fields_written.count(f) != 0);
        if (fs == nullptr || fs->kind != FieldKind::sparse) continue;
        const auto sparse_arg = [&](const char* suffix, ArgType t, Elem elem, ArgSource::Kind kind) {
            KernelArg a;
            a.name = "sp_" + f + "_" + suffix;
            a.type = t;
            a.elem = elem;
            a.src.kind = kind;
            a.src.name = f;
            info.args.push_back(std::move(a));
        };
        sparse_arg("key", ArgType::buffer_const, plan.config.block.index64() ? Elem::i64 : Elem::u32, ArgSource::Kind::sparse_key);
        sparse_arg("val", ArgType::buffer_const, Elem::u32, ArgSource::Kind::sparse_value);
        sparse_arg("bits", ArgType::u32, Elem::u32, ArgSource::Kind::sparse_bits);
        sparse_arg("count", ArgType::u32, Elem::u32, ArgSource::Kind::sparse_count);
    }

    for (const std::string& s : kp.sets) {
        KernelArg a;
        a.name = "parity_" + s;
        a.type = ArgType::u32;
        a.elem = Elem::u32;
        a.src.kind = ArgSource::Kind::parity;
        a.src.name = s;
        info.args.push_back(std::move(a));
    }

    const bool needs_step = std::any_of(kp.params.begin(), kp.params.end(), [](const std::string& p) {
        return p == "stg_meta" || p == "stg_bc_meta";
    });
    if (needs_step) {
        KernelArg a;
        a.name = "step_number";
        a.type = ArgType::u64;
        a.elem = Elem::u64;
        a.src.kind = ArgSource::Kind::step;
        info.args.push_back(std::move(a));
    }

    for (const std::string& name : kp.params) {
        const ParamState& st = params.at(name);
        if (st.folded) continue;
        const auto scalar = [&](const std::string& arg, ArgType t, std::uint32_t comp) {
            KernelArg a;
            a.name = arg;
            a.type = t;
            a.elem = t == ArgType::i32 ? Elem::i32 : Elem::f32;
            a.src.kind = ArgSource::Kind::param;
            a.src.name = name;
            a.src.component = comp;
            info.args.push_back(std::move(a));
        };
        switch (st.decl.type) {
            case ParamType::f32: scalar("p_" + name, ArgType::f32, 0); break;
            case ParamType::i32: scalar("p_" + name, ArgType::i32, 0); break;
            case ParamType::vec3:
                for (std::uint32_t c = 0; c < 3; ++c) scalar("p_" + name + "_" + std::to_string(c), ArgType::f32, c);
                break;
            case ParamType::f32_array: {
                KernelArg a;
                a.name = "p_" + name;
                a.type = ArgType::buffer_const;
                a.elem = Elem::f32;
                a.src.kind = ArgSource::Kind::param_array;
                a.src.name = name;
                info.args.push_back(std::move(a));
                break;
            }
        }
    }
    return info;
}

}
