#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/scheduler/graph.hpp"

namespace turbolbm::sim {

namespace {

void bind(std::vector<ScheduledPass>& records, const model::ProgramSource& program) {
    std::vector<ScheduledPass> out;
    for (ScheduledPass& r : records) {
        if (r.role == PassRole::exchange || r.role == PassRole::view) {
            out.push_back(std::move(r));
            continue;
        }
        const bool fused = r.role == PassRole::fused;
        bool found = false;
        for (const model::KernelInfo& k : program.kernels) {
            if (k.role != (fused ? model::KernelRole::fused : model::KernelRole::pass) || k.instance != r.name) continue;
            if (fused && k.flavour != r.flavour) continue;
            ScheduledPass b = r;
            b.kernel = k.name;
            out.push_back(std::move(b));
            found = true;
            if (fused) break;
        }
        if (!found)
            throw Error(ErrorKind::Configuration, std::string(fused ? "fused instance '" : "pass '") + r.name + "' has no kernel in the program (bound by role, instance and flavour)");
    }
    records = std::move(out);
}

}

void bind_kernels(Schedule& s, const model::ProgramSource& program) {
    bind(s.setup, program);
    for (StepClass& c : s.steps) bind(c.passes, program);
    bind(s.moments, program);
}

}
