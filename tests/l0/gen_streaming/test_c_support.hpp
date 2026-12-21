#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>
#include "../../common/text_util.hpp"

namespace turbolbm_test_7c {

using turbolbm::test::split_lines;
using turbolbm::test::strip_comments;

inline std::size_t count(const std::string& hay, std::string_view needle) {
    std::size_t n = 0;
    for (std::size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + needle.size())) ++n;
    return n;
}

inline bool is_ident(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }

inline std::size_t count_word(const std::string& hay, std::string_view word) {
    std::size_t n = 0;
    for (std::size_t p = hay.find(word); p != std::string::npos; p = hay.find(word, p + word.size())) {
        const bool left = p == 0 || !is_ident(hay[p - 1]);
        const bool right = p + word.size() >= hay.size() || !is_ident(hay[p + word.size()]);
        if (left && right) ++n;
    }
    return n;
}

inline std::string trim(std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\r')) s.pop_back();
    return s;
}

inline std::string squeeze(const std::string& s) {
    std::string out;
    for (const char c : s)
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') out += c;
    return out;
}

inline bool has_line(const std::string& text, const std::string& wanted) {
    for (const std::string& l : split_lines(text))
        if (trim(l) == wanted) return true;
    return false;
}

inline std::string raw_body_of(const std::string& text, const std::string& name) {
    const std::string head = "static inline void " + name + "(";
    std::string out;
    bool inside = false;
    for (const std::string& l : split_lines(text)) {
        if (!inside && l.rfind(head, 0) == 0) inside = true;
        if (inside) {
            out += l + "\n";
            if (l == "}") break;
        }
    }
    return out;
}

inline std::string body_of(const std::string& text, const std::string& name) { return strip_comments(raw_body_of(text, name)); }

inline std::size_t find_line(const std::vector<std::string>& lines, const std::string& wanted, std::size_t from = 0) {
    for (std::size_t i = from; i < lines.size(); ++i)
        if (trim(lines[i]) == wanted) return i;
    return lines.size();
}

inline std::vector<std::string> brace_block(const std::vector<std::string>& lines, std::size_t first) {
    std::vector<std::string> out;
    int depth = 0;
    for (std::size_t i = first; i < lines.size(); ++i) {
        out.push_back(lines[i]);
        for (const char c : lines[i]) {
            if (c == '{') ++depth;
            if (c == '}') --depth;
        }
        if (depth == 0) return out;
    }
    return {};
}

}
