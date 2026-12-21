#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "model/assembler/assembler.hpp"

namespace turbolbm::test {

inline std::vector<std::string> split_lines(const std::string& t) {
    std::vector<std::string> v;
    std::size_t b = 0;
    while (b < t.size()) {
        const std::size_t e = t.find('\n', b);
        v.push_back(t.substr(b, e == std::string::npos ? std::string::npos : e - b));
        if (e == std::string::npos) break;
        b = e + 1;
    }
    return v;
}

inline std::vector<std::string> lines_of(const std::string& t) { return split_lines(t); }

inline std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r");
    return b == std::string::npos ? std::string() : s.substr(b, s.find_last_not_of(" \t\r") - b + 1);
}

inline std::size_t count_of(std::string_view hay, std::string_view needle) {
    std::size_t n = 0;
    for (std::size_t p = hay.find(needle); p != std::string_view::npos; p = hay.find(needle, p + needle.size())) ++n;
    return n;
}

inline std::string strip_comments(const std::string& t) {
    std::string out;
    for (std::size_t i = 0; i < t.size();) {
        if (t.compare(i, 2, "/*") == 0) {
            const std::size_t e = t.find("*/", i + 2);
            i = e == std::string::npos ? t.size() : e + 2;
        } else if (t.compare(i, 2, "//") == 0) {
            while (i < t.size() && t[i] != '\n') ++i;
        } else {
            out += t[i++];
        }
    }
    return out;
}

inline std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline bool ends_with(const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

inline std::ptrdiff_t index_of(const std::vector<std::string>& v, const std::string& s) {
    const auto it = std::find(v.begin(), v.end(), s);
    return it == v.end() ? -1 : it - v.begin();
}

inline std::string hex(std::uint64_t v) {
    std::ostringstream s;
    s << "0x" << std::hex << std::setw(16) << std::setfill('0') << v << "ull";
    return s.str();
}

inline std::uint64_t fnv1a64(const std::string& s) {
    std::uint64_t h = 14695981039346656037ull;
    for (const char c : s) {
        h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(c));
        h *= 1099511628211ull;
    }
    return h;
}

inline std::filesystem::path fresh_dir(const std::string& name) {
    const std::filesystem::path d = std::filesystem::path("test-output") / name;
    std::error_code ec;
    std::filesystem::remove_all(d, ec);
    std::filesystem::create_directories(d);
    return d;
}

inline const turbolbm::model::KernelInfo* find_kernel(const turbolbm::model::ProgramSource& ps, const std::string& name) {
    for (const turbolbm::model::KernelInfo& k : ps.kernels)
        if (k.name == name) return &k;
    return nullptr;
}

inline std::vector<std::string> kernel_names(const turbolbm::model::ProgramSource& ps) {
    std::vector<std::string> v;
    for (const turbolbm::model::KernelInfo& k : ps.kernels) v.push_back(k.name);
    return v;
}

inline std::vector<std::string> kernel_lines(const std::string& text, const std::string& head_prefix) {
    std::vector<std::string> out;
    bool in = false;
    for (const std::string& raw : split_lines(text)) {
        const std::string l = trim(raw);
        if (!in && l.rfind(head_prefix, 0) == 0) in = true;
        else if (in && (l.rfind("KERNEL void ", 0) == 0 || l.rfind("/* ==== kernel ", 0) == 0)) break;
        if (in && !l.empty()) out.push_back(l);
    }
    return out;
}

}
