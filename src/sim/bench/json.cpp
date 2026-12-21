#include <charconv>
#include <cmath>
#include <utility>

#include "base/error.hpp"
#include "base/escape.hpp"
#include "sim/bench/bench.hpp"

namespace turbolbm::sim::bench {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, "json: " + msg); }

void put_number(std::string& out, double v) {
    if (!std::isfinite(v)) {
        out += "null";
        return;
    }
    if (v == std::floor(v) && std::fabs(v) < 9.007199254740992e15) {
        out += std::to_string(static_cast<long long>(v));
        return;
    }
    char buf[48];
    const auto r = std::to_chars(buf, buf + sizeof buf, v);
    out.append(buf, r.ptr);
}

void put_string(std::string& out, const std::string& s) {
    out += '"' + escape_string(s) + '"';
}

struct Parser {
    std::string_view t;
    std::size_t i = 0;

    void ws() {
        while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) ++i;
    }
    char peek() const { return i < t.size() ? t[i] : '\0'; }
    void expect(char c) {
        if (peek() != c) fail(std::string("expected '") + c + "' at offset " + std::to_string(i));
        ++i;
    }
    bool literal(std::string_view w) {
        if (t.substr(i, w.size()) == w) {
            i += w.size();
            return true;
        }
        return false;
    }

    static void utf8(std::string& s, unsigned cp) {
        if (cp < 0x80) {
            s += static_cast<char>(cp);
        } else if (cp < 0x800) {
            s += static_cast<char>(0xC0 | (cp >> 6));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            s += static_cast<char>(0xE0 | (cp >> 12));
            s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            s += static_cast<char>(0xF0 | (cp >> 18));
            s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            s += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    unsigned hex4() {
        if (i + 4 > t.size()) fail("truncated \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = t[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned>(c - 'A' + 10);
            else fail("bad \\u escape");
        }
        return v;
    }
    std::string str() {
        expect('"');
        std::string s;
        for (;;) {
            if (i >= t.size()) fail("unterminated string");
            const char c = t[i++];
            if (c == '"') break;
            if (c != '\\') {
                s += c;
                continue;
            }
            if (i >= t.size()) fail("unterminated escape");
            const char e = t[i++];
            switch (e) {
                case '"': s += '"'; break;
                case '\\': s += '\\'; break;
                case '/': s += '/'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'n': s += '\n'; break;
                case 'r': s += '\r'; break;
                case 't': s += '\t'; break;
                case 'u': {
                    unsigned cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && t.substr(i, 2) == "\\u") {
                        i += 2;
                        const unsigned lo = hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(s, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        return s;
    }

    Json value(int depth) {
        if (depth > 200) fail("nesting too deep");
        ws();
        const char c = peek();
        if (c == '{') {
            ++i;
            Json o = Json::object();
            ws();
            if (peek() == '}') {
                ++i;
                return o;
            }
            for (;;) {
                ws();
                const std::string k = str();
                ws();
                expect(':');
                o[k] = value(depth + 1);
                ws();
                if (peek() == ',') {
                    ++i;
                    continue;
                }
                expect('}');
                return o;
            }
        }
        if (c == '[') {
            ++i;
            Json a = Json::array();
            ws();
            if (peek() == ']') {
                ++i;
                return a;
            }
            for (;;) {
                a.push_back(value(depth + 1));
                ws();
                if (peek() == ',') {
                    ++i;
                    continue;
                }
                expect(']');
                return a;
            }
        }
        if (c == '"') return Json(str());
        if (literal("true")) return Json(true);
        if (literal("false")) return Json(false);
        if (literal("null")) return Json();
        if (c == '-' || (c >= '0' && c <= '9')) {
            const std::size_t b = i;
            while (i < t.size() && (t[i] == '-' || t[i] == '+' || t[i] == '.' || t[i] == 'e' || t[i] == 'E' || (t[i] >= '0' && t[i] <= '9'))) ++i;
            double v = 0.0;
            const auto r = std::from_chars(t.data() + b, t.data() + i, v);
            if (r.ec != std::errc() || r.ptr != t.data() + i) fail("bad number at offset " + std::to_string(b));
            return Json(v);
        }
        fail("unexpected character at offset " + std::to_string(i));
    }
};

void dump_into(const Json& j, std::string& out) {
    switch (j.type()) {
        case Json::Type::null: out += "null"; break;
        case Json::Type::boolean: out += j.as_bool() ? "true" : "false"; break;
        case Json::Type::number: put_number(out, j.as_number()); break;
        case Json::Type::string: put_string(out, j.as_string()); break;
        case Json::Type::array:
            out += '[';
            for (std::size_t k = 0; k < j.size(); ++k) {
                if (k) out += ',';
                out += j.at(k).dump();
            }
            out += ']';
            break;
        case Json::Type::object:
            break;
    }
}

}

Json::Json() = default;
Json::Json(std::nullptr_t) {}
Json::Json(bool v) : type_(Type::boolean), b_(v) {}
Json::Json(int v) : type_(Type::number), n_(static_cast<double>(v)) {}
Json::Json(std::uint32_t v) : type_(Type::number), n_(static_cast<double>(v)) {}
Json::Json(std::int64_t v) : type_(Type::number), n_(static_cast<double>(v)) {}
Json::Json(std::uint64_t v) : type_(Type::number), n_(static_cast<double>(v)) {}
Json::Json(double v) : type_(Type::number), n_(v) {}
Json::Json(const char* v) : type_(Type::string), s_(v) {}
Json::Json(std::string v) : type_(Type::string), s_(std::move(v)) {}

Json Json::array() {
    Json j;
    j.type_ = Type::array;
    return j;
}
Json Json::object() {
    Json j;
    j.type_ = Type::object;
    return j;
}
Json::Type Json::type() const { return type_; }

bool Json::as_bool() const {
    if (type_ != Type::boolean) fail("value is not a boolean");
    return b_;
}
double Json::as_number() const {
    if (type_ != Type::number) fail("value is not a number");
    return n_;
}
const std::string& Json::as_string() const {
    if (type_ != Type::string) fail("value is not a string");
    return s_;
}
std::size_t Json::size() const { return (type_ == Type::array || type_ == Type::object) ? vals_.size() : 0; }

const Json& Json::at(std::size_t i) const {
    if (type_ != Type::array) fail("value is not an array");
    if (i >= vals_.size()) fail("array index " + std::to_string(i) + " out of range");
    return vals_[i];
}
bool Json::has(std::string_view key) const {
    if (type_ != Type::object) return false;
    for (const std::string& k : keys_)
        if (k == key) return true;
    return false;
}
const Json& Json::at(std::string_view key) const {
    if (type_ != Type::object) fail("value is not an object (looking for '" + std::string(key) + "')");
    for (std::size_t i = 0; i < keys_.size(); ++i)
        if (keys_[i] == key) return vals_[i];
    fail("no member '" + std::string(key) + "'");
}
Json& Json::operator[](std::string_view key) {
    if (type_ == Type::null) type_ = Type::object;
    if (type_ != Type::object) fail("value is not an object (member '" + std::string(key) + "')");
    for (std::size_t i = 0; i < keys_.size(); ++i)
        if (keys_[i] == key) return vals_[i];
    keys_.emplace_back(key);
    vals_.emplace_back();
    return vals_.back();
}
void Json::push_back(Json v) {
    if (type_ == Type::null) type_ = Type::array;
    if (type_ != Type::array) fail("value is not an array");
    vals_.push_back(std::move(v));
}

std::string Json::dump() const {
    std::string out;
    if (type_ != Type::object) {
        dump_into(*this, out);
        return out;
    }
    out += '{';
    for (std::size_t i = 0; i < keys_.size(); ++i) {
        if (i) out += ',';
        put_string(out, keys_[i]);
        out += ':';
        out += vals_[i].dump();
    }
    out += '}';
    return out;
}

Json Json::parse(std::string_view text) {
    Parser p{text};
    Json v = p.value(0);
    p.ws();
    if (p.i != text.size()) fail("trailing characters at offset " + std::to_string(p.i));
    return v;
}

}
