#include "model/assembler/lexer.hpp"

#include <cctype>

namespace turbolbm::model {

namespace {

bool ident_start(char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0 || c == '_'; }
bool ident_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

}

std::string strip_comments_and_strings(std::string_view t) {
    std::string out;
    out.reserve(t.size());
    std::size_t i = 0;
    while (i < t.size()) {
        const char c = t[i];
        if (c == '/' && i + 1 < t.size() && t[i + 1] == '/') {
            while (i < t.size() && t[i] != '\n') {
                if (t[i] == '\\' && i + 1 < t.size() && t[i + 1] == '\n') { out += '\n'; ++i; }
                else if (t[i] == '\\' && i + 2 < t.size() && t[i + 1] == '\r' && t[i + 2] == '\n') { out += '\n'; i += 2; }
                ++i;
            }
            out += ' ';
        } else if (c == '/' && i + 1 < t.size() && t[i + 1] == '*') {
            i += 2;
            while (i < t.size() && !(t[i] == '*' && i + 1 < t.size() && t[i + 1] == '/')) {
                if (t[i] == '\n') out += '\n';
                ++i;
            }
            i = i + 2 <= t.size() ? i + 2 : t.size();
            out += ' ';
        } else if (c == '"' || c == '\'') {
            ++i;
            while (i < t.size() && t[i] != c && t[i] != '\n') {
                if (t[i] == '\\' && i + 1 < t.size()) ++i;
                ++i;
            }
            if (i < t.size() && t[i] == c) ++i;
            out += ' ';
        } else {
            out += c;
            ++i;
        }
    }
    return out;
}

std::set<std::string> identifier_tokens(std::string_view text) {
    const std::string s = strip_comments_and_strings(text);
    std::set<std::string> out;
    std::size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (std::isdigit(static_cast<unsigned char>(c)) != 0) {
            ++i;
            while (i < s.size()) {
                const char d = s[i];
                const bool sign = (d == '+' || d == '-') && (s[i - 1] == 'e' || s[i - 1] == 'E' || s[i - 1] == 'p' || s[i - 1] == 'P');
                if (ident_char(d) || d == '.' || sign) ++i;
                else break;
            }
        } else if (ident_start(c)) {
            const std::size_t b = i;
            while (i < s.size() && ident_char(s[i])) ++i;
            out.insert(s.substr(b, i - b));
        } else {
            ++i;
        }
    }
    return out;
}

}
