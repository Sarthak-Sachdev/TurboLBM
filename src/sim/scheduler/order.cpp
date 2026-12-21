#include <algorithm>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim/scheduler/internal.hpp"

namespace turbolbm::sim {

namespace {

[[noreturn]] void fail(const std::string& what) { throw Error(ErrorKind::Configuration, what); }

bool names(const PassNode& n, const std::string& x) {
    if (n.role == PassRole::fused) return n.name == x || x == "fused";
    return n.name == x || (!n.module.empty() && (n.module == x || n.module + "/" + n.name == x));
}

bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

using Edges = std::vector<std::vector<std::size_t>>;

void add_order_edges(const std::vector<const PassNode*>& nodes, Edges& succ) {
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i]->role == PassRole::fused) continue;
        for (std::size_t j = 0; j < nodes.size(); ++j) {
            if (i == j) continue;
            for (const std::string& x : nodes[i]->after)
                if (names(*nodes[j], x)) succ[j].push_back(i);
            for (const std::string& x : nodes[i]->before)
                if (names(*nodes[j], x)) succ[i].push_back(j);
        }
    }
}

std::vector<std::size_t> sort_nodes(const std::vector<const PassNode*>& nodes, const Edges& succ, const char* what) {
    const std::size_t n = nodes.size();
    std::vector<std::size_t> indegree(n, 0);
    for (const auto& s : succ)
        for (const std::size_t j : s) ++indegree[j];
    std::set<std::size_t> ready;
    for (std::size_t i = 0; i < n; ++i)
        if (indegree[i] == 0) ready.insert(i);
    std::vector<std::size_t> order;
    while (!ready.empty()) {
        const std::size_t i = *ready.begin();
        ready.erase(ready.begin());
        order.push_back(i);
        for (const std::size_t j : succ[i])
            if (--indegree[j] == 0) ready.insert(j);
    }
    if (order.size() == n) return order;

    std::set<std::size_t> rest;
    for (std::size_t i = 0; i < n; ++i)
        if (indegree[i] != 0) rest.insert(i);
    for (bool changed = true; changed;) {
        changed = false;
        for (auto it = rest.begin(); it != rest.end();) {
            const bool has_successor = std::any_of(succ[*it].begin(), succ[*it].end(), [&](std::size_t j) { return rest.count(j) != 0; });
            if (has_successor) {
                ++it;
            } else {
                it = rest.erase(it);
                changed = true;
            }
        }
    }
    std::string list;
    for (const std::size_t i : rest) list += (list.empty() ? "'" : ", '") + nodes[i]->name + "'";
    fail(std::string("ARCH-12: the order (after / before) of the ") + what + " passes has a cycle: " + list);
}

bool has_phase(const PassNode& p, model::PassPhase ph) { return std::find(p.phases.begin(), p.phases.end(), ph) != p.phases.end(); }

void check_names(const ProgramGraph& g) {
    const auto known = [&](const std::string& x) {
        if (x == "fused" || has(g.modules, x)) return true;
        for (const auto& inst : g.instances)
            if (!inst.empty() && inst.front().name == x) return true;
        return std::any_of(g.passes.begin(), g.passes.end(), [&](const PassNode& p) { return names(p, x); });
    };
    for (const PassNode& p : g.passes)
        for (const auto* list : {&p.after, &p.before})
            for (const std::string& x : *list)
                if (!known(x)) fail("ARCH-12: pass '" + p.name + "' of module '" + p.module + "' is ordered by after / before against '" + x + "', which names no pass, module or fused instance of the program");
}

}

std::vector<SeqItem> order_step(const ProgramGraph& g) {
    check_names(g);
    for (const PassNode& p : g.passes)
        for (const auto& inst : g.instances)
            if (!inst.empty() && inst.front().name == p.name)
                fail("ARCH-39: the fused instance '" + p.name + "' has the name of a [[pass]] of module '" + p.module + "'");

    std::vector<const PassNode*> nodes;
    std::vector<SeqItem> items;
    for (std::size_t k = 0; k < g.instances.size(); ++k) {
        if (g.instances[k].empty()) continue;
        nodes.push_back(&g.instances[k].front());
        items.push_back({true, k});
    }
    const std::size_t n_instances = nodes.size();
    for (std::size_t j = 0; j < g.passes.size(); ++j)
        if (has_phase(g.passes[j], model::PassPhase::step)) {
            nodes.push_back(&g.passes[j]);
            items.push_back({false, j});
        }

    Edges succ(nodes.size());
    for (std::size_t i = 1; i < n_instances; ++i) succ[i - 1].push_back(i);
    add_order_edges(nodes, succ);
    const std::vector<std::size_t> order = sort_nodes(nodes, succ, "step");

    if (n_instances > 0) {
        const auto reach = [&](const Edges& e) {
            std::vector<bool> seen(nodes.size(), false);
            std::vector<std::size_t> stack;
            for (std::size_t i = 0; i < n_instances; ++i) stack.push_back(i);
            while (!stack.empty()) {
                const std::size_t i = stack.back();
                stack.pop_back();
                for (const std::size_t j : e[i])
                    if (!seen[j]) {
                        seen[j] = true;
                        stack.push_back(j);
                    }
            }
            return seen;
        };
        Edges pred(nodes.size());
        for (std::size_t i = 0; i < nodes.size(); ++i)
            for (const std::size_t j : succ[i]) pred[j].push_back(i);
        const std::vector<bool> after_fused = reach(succ), before_fused = reach(pred);
        for (std::size_t i = n_instances; i < nodes.size(); ++i)
            if (!after_fused[i] && !before_fused[i])
                fail("ARCH-12: step pass '" + nodes[i]->name + "' of module '" + nodes[i]->module + "' has no order against the fused pass (after / before, or the token fused)");
    }

    std::vector<SeqItem> out;
    for (const std::size_t i : order) out.push_back(items[i]);
    return out;
}

std::vector<std::size_t> order_finalise(const ProgramGraph& g) {
    std::vector<const PassNode*> nodes;
    std::vector<std::size_t> index;
    for (std::size_t j = 0; j < g.passes.size(); ++j)
        if (has_phase(g.passes[j], model::PassPhase::finalise)) {
            nodes.push_back(&g.passes[j]);
            index.push_back(j);
        }
    Edges succ(nodes.size());
    add_order_edges(nodes, succ);
    std::vector<std::size_t> out;
    for (const std::size_t i : sort_nodes(nodes, succ, "finalisation")) out.push_back(index[i]);
    return out;
}

}
