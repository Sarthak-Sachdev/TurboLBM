#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace turbolbm_m111a {

inline std::vector<std::string> tagged(const std::vector<std::string>& texts, std::string_view tag) {
    const std::string prefix = "[" + std::string(tag) + "]";
    std::vector<std::string> out;
    for (const std::string& t : texts)
        if (t.compare(0, prefix.size(), prefix) == 0) out.push_back(t);
    return out;
}

inline std::vector<std::string> warn_view(const std::vector<std::string>& texts, std::string_view tag) { return tagged(texts, tag); }

}
