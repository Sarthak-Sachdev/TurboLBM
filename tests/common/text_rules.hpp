#pragma once

#include <cctype>
#include <cstddef>
#include <regex>
#include <string>
#include <vector>

namespace turbolbm::test {

struct TextRuleReport {
    std::size_t heads = 0;
    std::vector<std::string> offenders;
};

namespace text_rules_detail {

inline bool ident_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

inline std::string squeeze(const std::string& s) {
    std::string out;
    bool space = false;
    for (char c : s) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            space = !out.empty();
            continue;
        }
        if (space) out += ' ';
        space = false;
        out += c;
    }
    return out;
}

inline bool has_word(const std::string& s, const std::string& w) {
    for (std::size_t p = s.find(w); p != std::string::npos; p = s.find(w, p + 1)) {
        const bool l = p == 0 || !ident_char(s[p - 1]), r = p + w.size() >= s.size() || !ident_char(s[p + w.size()]);
        if (l && r) return true;
    }
    return false;
}

}

inline TextRuleReport scan_vector3_parameters(const std::string& text) {
    using namespace text_rules_detail;
    static const std::regex bad(R"(\b((u?(char|short|int|long))|float|double|half)3\b)");
    TextRuleReport r;
    for (std::size_t open = text.find('('); open != std::string::npos; open = text.find('(', open + 1)) {
        std::size_t e = open;
        while (e > 0 && std::isspace(static_cast<unsigned char>(text[e - 1]))) --e;
        std::size_t b = e;
        while (b > 0 && ident_char(text[b - 1])) --b;
        if (b == e) continue;
        const std::string name = text.substr(b, e - b);
        if (name == "if" || name == "for" || name == "while" || name == "switch" || name == "return" || name == "sizeof" ||
            name == "__attribute__" || name == "else")
            continue;
        std::size_t s = b;
        while (s > 0 && text[s - 1] != '\n' && text[s - 1] != ';' && text[s - 1] != '{' && text[s - 1] != '}') --s;
        const std::string prefix = text.substr(s, b - s);
        if (prefix.find('#') != std::string::npos || prefix.find('=') != std::string::npos) continue;
        std::size_t t = prefix.size();
        while (t > 0 && std::isspace(static_cast<unsigned char>(prefix[t - 1]))) --t;
        if (t == 0 || !(ident_char(prefix[t - 1]) || prefix[t - 1] == '*')) continue;
        std::size_t w = t;
        while (w > 0 && ident_char(prefix[w - 1])) --w;
        const std::string last = prefix.substr(w, t - w);
        if (last == "return" || last == "else" || last == "case" || last == "goto") continue;
        int depth = 0;
        std::size_t close = open;
        for (; close < text.size(); ++close) {
            if (text[close] == '(') ++depth;
            if (text[close] == ')' && --depth == 0) break;
        }
        if (close >= text.size()) continue;
        std::size_t a = close + 1;
        while (a < text.size() && std::isspace(static_cast<unsigned char>(text[a]))) ++a;
        if (a >= text.size() || (text[a] != '{' && text[a] != ';')) continue;
        const std::string head = squeeze(prefix + name + text.substr(open, close - open + 1));
        if (prefix.find("//") != std::string::npos || prefix.find('"') != std::string::npos) continue;
        if (has_word(prefix, "KERNEL") || has_word(prefix, "kernel") || has_word(prefix, "__kernel")) continue;
        ++r.heads;
        const std::string params = text.substr(open + 1, close - open - 1);
        if (std::regex_search(params, bad)) r.offenders.push_back(head);
    }
    return r;
}

}
