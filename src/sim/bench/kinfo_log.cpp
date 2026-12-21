#include <map>
#include <regex>

#include "sim/bench/m114.hpp"
#include "sim/bench/internal.hpp"

namespace turbolbm::sim::bench {

Json parse_kinfo_log(std::string_view log) {
    struct Fn { std::string name; bool entry = false; long registers = -1, stack = 0, stores = 0, loads = 0; };
    std::vector<Fn> fns;
    std::map<std::string, std::size_t> index;
    auto get = [&](const std::string& name) -> Fn& {
        const auto it = index.find(name);
        if (it != index.end()) return fns[it->second];
        index[name] = fns.size();
        fns.push_back(Fn{name});
        return fns.back();
    };
    static const std::regex entry_re("Compiling entry function '([^']+)'");
    static const std::regex props_re("Function properties for (\\S+)");
    static const std::regex frame_re("([0-9]+) bytes stack frame, ([0-9]+) bytes spill stores, ([0-9]+) bytes spill loads");
    static const std::regex used_re("Used ([0-9]+) registers");
    std::string entry, props;
    for (const std::string& line : detail::split(log, '\n')) {
        std::smatch m;
        if (std::regex_search(line, m, entry_re)) {
            entry = m[1];
            get(entry).entry = true;
        } else if (std::regex_search(line, m, props_re)) {
            props = m[1];
            get(props);
        } else if (std::regex_search(line, m, frame_re)) {
            if (props.empty()) continue;
            Fn& f = get(props);
            f.stack = std::stol(m[1]);
            f.stores = std::stol(m[2]);
            f.loads = std::stol(m[3]);
        } else if (std::regex_search(line, m, used_re)) {
            if (!entry.empty()) get(entry).registers = std::stol(m[1]);
        }
    }
    Json a = Json::array();
    for (const Fn& f : fns) {
        Json o = Json::object();
        o["name"] = f.name;
        o["kind"] = f.entry ? "entry" : "function";
        o["registers"] = f.entry && f.registers >= 0 ? Json(static_cast<std::int64_t>(f.registers)) : Json();
        o["stack_bytes"] = static_cast<std::int64_t>(f.stack);
        o["spill_stores"] = static_cast<std::int64_t>(f.stores);
        o["spill_loads"] = static_cast<std::int64_t>(f.loads);
        a.push_back(o);
    }
    return a;
}

}
