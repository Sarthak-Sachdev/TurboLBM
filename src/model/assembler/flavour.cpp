#include "model/assembler/flavour.hpp"

namespace turbolbm::model {

namespace {

bool relaxation_writes_field(const ProgramPlan& plan) {
    for (const FragmentDecl* d : plan.active.fragments(Stage::relaxation))
        for (const Access& a : d->writes)
            if (a.kind == Access::Kind::field) return true;
    return false;
}

}

FlavourRule flavour_rule(Flavour f, const ProgramPlan& plan) {
    switch (f) {
        case Flavour::lean: return {"lean", Stage::store, false};
        case Flavour::writing: return {"writing", Stage::store, false};
        case Flavour::moments_only: break;
    }
    return {"moments", relaxation_writes_field(plan) ? Stage::relaxation : Stage::observe, true};
}

}
