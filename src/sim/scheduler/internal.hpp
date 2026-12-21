#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "sim/scheduler/graph.hpp"

namespace turbolbm::sim {

struct SeqItem {
    bool instance = false;
    std::size_t index = 0;
};

std::vector<SeqItem> order_step(const ProgramGraph&);
std::vector<std::size_t> order_finalise(const ProgramGraph&);

struct DirtyParts : std::set<std::pair<std::string, std::string>> {
    std::map<std::pair<std::string, std::string>, std::vector<std::shared_ptr<const model::CellClass>>> narrow;
};

struct Placed {
    std::vector<ScheduledPass> passes;
    DirtyParts dirty;
};

DirtyParts all_halo_parts(const ProgramGraph&);
Placed place(const ProgramGraph&, const std::vector<const PassNode*>& sequence, DirtyParts start, const std::vector<PartUse>& boundary);

}
