#include <set>

#include "model/assembler/lexer.hpp"
#include "model/assembler/module_pass.hpp"
#include "model/assembler/signature.hpp"
#include "model/gen_storage/gen_storage.hpp"

namespace turbolbm::model {

namespace {

void emit_lines(Emitter& e, const std::string& text) {
    std::size_t b = 0;
    while (b < text.size()) {
        const auto n = text.find('\n', b);
        e.line(text.substr(b, n == std::string::npos ? std::string::npos : n - b));
        if (n == std::string::npos) break;
        b = n + 1;
    }
}

std::set<std::string> fragment_tokens(const ProgramPlan& plan) {
    std::set<std::string> tokens = module_text_tokens(plan.active);
    for (const KernelPlan& kp : plan.kernels)
        for (const auto& groups : kp.stages)
            for (const StageGroup& g : groups)
                for (const PlacedFragment& pf : g.fragments) {
                    if (!pf.decl->file) continue;
                    const auto it = pf.module->fragment_text.find(*pf.decl->file);
                    if (it == pf.module->fragment_text.end()) continue;
                    const auto ids = identifier_tokens(it->second);
                    tokens.insert(ids.begin(), ids.end());
                }
    return tokens;
}

void emit_sparse_find(Emitter& e, bool index64) {
    const std::string mul = index64 ? "11400714819323198485ul" : "2654435769u";
    const std::string width = index64 ? "64u" : "32u";
    const std::string empty = index64 ? "0xFFFFFFFFFFFFFFFFul" : "0xFFFFFFFFu";
    e.line("__attribute__((always_inline))");
    e.line("static inline int turbolbm_sparse_find(const GLOBAL index_t* restrict key, const GLOBAL uint* restrict val, const uint bits, const index_t k)");
    e.line("{");
    e.line("    if (bits == 0u) return -1;");
    e.line("    const index_t mask = (((index_t)1) << bits) - (index_t)1;");
    e.line("    index_t i = (index_t)(k * " + mul + ") >> (" + width + " - bits);");
    e.line("    for (index_t p = (index_t)0; p <= mask; ++p) {");
    e.line("        const index_t s = key[i];");
    e.line("        if (s == k) return (int)val[i];");
    e.line("        if (s == " + empty + ") return -1;");
    e.line("        i = (i + (index_t)1) & mask;");
    e.line("    }");
    e.line("    return -1;");
    e.line("}");
    e.line("#define sparse_find(name, cell) turbolbm_sparse_find(sp_##name##_key, sp_##name##_val, sp_##name##_bits, (index_t)(cell))");
}

}

void emit_accessor_section(Emitter& e, const ProgramPlan& plan) {
    std::vector<StorageBuffer> buffers;
    std::set<std::string> sets_seen;
    for (const KernelPlan& kp : plan.kernels)
        for (const std::string& s : kp.sets)
            if (sets_seen.insert(s).second) buffers.push_back({"pop_" + s, plan.sets.at(s).storage, plan.config.stochastic_rounding});

    std::vector<std::string> fields = {"celltype"};
    std::set<std::string> used;
    for (const KernelPlan& kp : plan.kernels) used.insert(kp.fields.begin(), kp.fields.end());
    for (const Module* m : plan.active.modules)
        for (const PassDecl& p : m->passes) {
            if (!pass_selected(plan.active, p)) continue;
            for (const auto* list : {&p.reads, &p.writes})
                for (const Access& x : *list)
                    if (const FieldSpec* fs = x.kind == Access::Kind::field ? plan.registry.fields.find(x.name) : nullptr)
                        if (fs->kind != FieldKind::ddf) used.insert(x.name);
        }
    const BlockGeometry& blk = plan.config.block;
    if (blk.split[0] || blk.split[1] || blk.split[2])
        for (const FieldSpec& fs : plan.registry.fields.fields())
            if (fs.halo == HaloMode::read && fs.name != "celltype" && fs.kind != FieldKind::ddf) used.insert(fs.name);
    for (const Module* m : plan.active.modules)
        for (const FieldDecl& f : m->fields)
            if (f.entries && f.entries->user) used.insert(f.name);
    for (const Module* m : plan.active.modules)
        if (m->name == "observe.reduce" || m->name == "observe.probes")
            for (const FieldSpec& fs : plan.registry.fields.fields())
                if ((fs.kind == FieldKind::scalar || fs.kind == FieldKind::vector) && fs.elem == Elem::f32 && fs.copies == 1) used.insert(fs.name);
    for (const Module* m : plan.active.modules)
        if (m->name == "free_surface")
            for (const char* f : {"fill_level", "curvature"})
                if (plan.registry.fields.find(f) != nullptr) used.insert(f);
    fields.insert(fields.end(), used.begin(), used.end());
    std::vector<std::uint32_t> components;
    std::vector<bool> sparse;
    for (const std::string& f : fields) {
        const FieldSpec* fs = f == "celltype" ? nullptr : plan.registry.fields.find(f);
        sparse.push_back(fs != nullptr && fs->kind == FieldKind::sparse);
        buffers.push_back({"fld_" + f, fs != nullptr ? fs->elem : plan.registry.celltypes.elem()});
        components.push_back(fs != nullptr ? fs->components : 1u);
    }
    emit_lines(e, accessor_section(buffers, plan.config.f16s));

    e.line("#define FIELD_READ(name, cell) FR_##name(cell)");
    const bool read_c = fragment_tokens(plan).count("FIELD_READ_C") != 0;
    if (read_c) e.line("#define FIELD_READ_C(name, cell, c) FRC_##name(cell, c)");
    std::set<std::string> written;
    for (const KernelPlan& kp : plan.kernels) written.insert(kp.fields_written.begin(), kp.fields_written.end());
    for (const TextPass& tp : text_passes(plan.active))
        for (const Access& a : tp.decl->writes)
            if (const FieldSpec* fs = a.kind == Access::Kind::field ? plan.registry.fields.find(a.name) : nullptr)
                if (fs->kind != FieldKind::ddf) written.insert(a.name);
    if (!written.empty()) {
        e.line("#define FIELD_WRITE(name, cell, v) FW_##name(cell, v)");
        e.line("#define FIELD_WRITE_C(name, cell, c, v) FWC_##name(cell, c, v)");
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const std::string& f = fields[i];
        if (sparse[i]) continue;
        const std::string p = "fld_" + f;
        e.line("#define FR_" + f + "(c) " + p + "_ld(" + p + ", (ulong)(c))");
        if (read_c && components[i] > 1) e.line("#define FRC_" + f + "(c, k) " + p + "_ld(" + p + ", (ulong)(k) * N_PAD + (ulong)(c))");
        if (written.count(f) == 0) continue;
        e.line("#define FW_" + f + "(c, v) " + p + "_st(" + p + ", (ulong)(c), (v))");
        if (components[i] > 1)
            e.line("#define FWC_" + f + "(c, k, v) " + p + "_st(" + p + ", (ulong)(k) * N_PAD + (ulong)(c), (v))");
    }

    bool any_sparse = false;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (!sparse[i]) continue;
        any_sparse = true;
        const std::string& f = fields[i];
        const std::string p = "fld_" + f;
        const std::string at = "(ulong)(k) * (ulong)sp_" + f + "_count + (ulong)(c)";
        e.line("#define FR_" + f + "(c) " + p + "_ld(" + p + ", (ulong)(c))");
        e.line("#define FRC_" + f + "(c, k) " + p + "_ld(" + p + ", " + at + ")");
        if (written.count(f) == 0) continue;
        e.line("#define FW_" + f + "(c, v) " + p + "_st(" + p + ", (ulong)(c), (v))");
        e.line("#define FWC_" + f + "(c, k, v) " + p + "_st(" + p + ", " + at + ", (v))");
    }
    if (any_sparse) emit_sparse_find(e, plan.config.block.index64());
}

}
