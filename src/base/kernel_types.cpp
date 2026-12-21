#include "base/kernel_types.hpp"

#include <cctype>
#include <cstddef>

namespace turbolbm {

void LineMap::add(LineSpan span) { spans_.push_back(std::move(span)); }

std::optional<std::pair<Origin, std::uint32_t>> LineMap::lookup(std::uint32_t line) const {
    for (const LineSpan& s : spans_) {
        if (line >= s.first && line <= s.last) {
            return std::make_pair(s.origin, s.origin.first_line + (line - s.first));
        }
    }
    return std::nullopt;
}

namespace {

bool is_digit(char c) { return c >= '0' && c <= '9'; }

bool read_number(std::string_view s, std::size_t& pos, std::uint32_t& value) {
    const std::size_t start = pos;
    std::uint64_t v = 0;
    while (pos < s.size() && is_digit(s[pos])) {
        v = v * 10 + static_cast<std::uint64_t>(s[pos] - '0');
        if (v > 0xFFFFFFFFull) return false;
        ++pos;
    }
    if (pos == start) return false;
    value = static_cast<std::uint32_t>(v);
    return true;
}

bool paren_starts_position(std::string_view log, std::size_t pos) {
    std::size_t j = pos;
    while (j > 0 && !std::isspace(static_cast<unsigned char>(log[j - 1]))) --j;
    if (j == pos) return pos == 0 || log[pos - 1] == '\n';
    const std::string_view token = log.substr(j, pos - j);
    const auto ends = [&](std::string_view e) { return token.size() >= e.size() && token.substr(token.size() - e.size()) == e; };
    return ends(".cl") || ends(".clh") || ends(">");
}

}

std::string LineMap::remap_log(std::string_view log) const {
    std::string out;
    out.reserve(log.size() + 32);
    std::size_t i = 0;
    auto emit_origin = [&](const Origin& o, std::uint32_t line_in_file) {
        if (!out.empty() && !std::isspace(static_cast<unsigned char>(out.back()))) out += ' ';
        out += o.module + ", " + o.file + ":" + std::to_string(line_in_file);
    };
    while (i < log.size()) {
        const char c = log[i];
        if (c == ':') {
            std::size_t p = i + 1;
            std::uint32_t line = 0, col = 0;
            if (read_number(log, p, line) && p < log.size() && log[p] == ':') {
                std::size_t p2 = p + 1;
                const std::size_t col_start = p2;
                if (read_number(log, p2, col) && p2 < log.size() && log[p2] == ':') {
                    if (auto hit = lookup(line)) {
                        emit_origin(hit->first, hit->second);
                        out += ':';
                        out.append(log.substr(col_start, p2 - col_start));
                        out += ':';
                    } else {
                        out.append(log.substr(i, p2 + 1 - i));
                    }
                    i = p2 + 1;
                    continue;
                }
            }
        } else if (c == '(' && paren_starts_position(log, i)) {
            std::size_t p = i + 1;
            std::uint32_t line = 0;
            if (read_number(log, p, line) && p < log.size() && log[p] == ')') {
                if (auto hit = lookup(line)) {
                    emit_origin(hit->first, hit->second);
                } else {
                    out.append(log.substr(i, p + 1 - i));
                }
                i = p + 1;
                continue;
            }
        }
        out += c;
        ++i;
    }
    return out;
}

}
