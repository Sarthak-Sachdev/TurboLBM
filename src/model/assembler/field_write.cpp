#include "model/assembler/field_write.hpp"

#include <algorithm>

#include "model/assembler/internal.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

namespace {

Access local_access(const std::string& set, const std::string& name) {
    Access a;
    a.kind = Access::Kind::local;
    a.set = set;
    a.name = name;
    a.text = set + "." + name;
    return a;
}

Access field_access(const std::string& name) {
    Access a;
    a.kind = Access::Kind::field;
    a.name = name;
    a.text = name;
    return a;
}

class FieldWriteGenerator final : public FragmentGenerator {
public:
    std::string_view name() const override { return "field_write"; }

    std::string body(const FragmentDecl& d, const KernelPlan&, const ProgramPlan& plan) const override {
        const std::string& s = d.set;
        const int dim = plan.sets.at(s).lat->dim;
        std::string out;
        const bool guard = writes_prescribed(plan.active, s);
        for (const std::string& o : plan.config.derived_outputs) {
            if (o == "rho") {
                out += "FIELD_WRITE(rho, n, " + s + ".rho);\n";
            } else if (o == "u") {
                for (int k = 0; k < dim; ++k)
                    out += "FIELD_WRITE_C(u, n, " + std::to_string(k) + ", " + s + ".u[" + std::to_string(k) + "]);\n";
            } else if (is_scalar_moment_field(plan, o)) {
                continue;
            } else {
                throw AssemblyError(ErrorCode::E_UNKNOWN_NAME, "ARCH-19", "output.fields", d.pos,
                                    "derived output '" + o + "' is not available; the derived outputs are rho and u");
            }
        }
        return guard ? "if (!" + s + ".prescribed) {\n" + out + "}\n" : out;
    }

    void narrow(FragmentDecl& d, const ModelConfig& cfg) const override {
        const std::vector<std::string>& o = cfg.derived_outputs;
        std::erase_if(d.writes, [&](const Access& a) { return a.kind == Access::Kind::field && std::find(o.begin(), o.end(), a.name) == o.end(); });
    }
};

}

Module output_fields_module(const ModelConfig& cfg, std::string_view set) {
    Module m;
    m.name = "output.fields";
    m.generator = "field_write";
    FragmentDecl d;
    d.id = "output.fields/observe." + std::string(set);
    d.stage = Stage::observe;
    d.set = std::string(set);
    d.flavours = FlavourSet{0b110};
    d.reads = {local_access(d.set, "rho"), local_access(d.set, "u"), local_access(d.set, "prescribed")};
    for (const std::string& o : cfg.derived_outputs) d.writes.push_back(field_access(o));
    m.fragments.push_back(std::move(d));
    return m;
}

const FragmentGenerator& field_write_generator() {
    static const FieldWriteGenerator g;
    return g;
}

}
