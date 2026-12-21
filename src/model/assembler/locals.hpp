#pragma once

#include <string>
#include <vector>

#include "model/assembler/internal.hpp"

namespace turbolbm::model {

struct LocalMember {
    std::string name;
    std::string decl;
    int first_writer = 0;
    std::vector<int> write_stages;
};

std::vector<LocalMember> local_members(const SetPlan&, const std::vector<std::string>& scalar_moments);

bool is_array_local(const std::string& name);

void check_write_rules(const ProgramPlan&, const PlanExtra&);

void check_locals(const ProgramPlan&, const PlanExtra&);

}
