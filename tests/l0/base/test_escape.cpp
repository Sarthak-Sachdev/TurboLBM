#include <ostream>

#include <doctest/doctest.h>

#include <cstdio>
#include <string>

#include "base/escape.hpp"

namespace {

std::string expected(unsigned c) {
    switch (c) {
        case '"': return "\\\"";
        case '\\': return "\\\\";
        case 0x08: return "\\b";
        case 0x09: return "\\t";
        case 0x0A: return "\\n";
        case 0x0C: return "\\f";
        case 0x0D: return "\\r";
        default: break;
    }
    if (c < 0x20) {
        char b[8];
        std::snprintf(b, sizeof b, "\\u%04x", c);
        return b;
    }
    return std::string(1, static_cast<char>(c));
}

}

TEST_CASE("escape_string: every byte 0x00 to 0xFF has its exact text") {
    for (unsigned c = 0; c <= 0xFF; ++c) {
        const std::string in(1, static_cast<char>(c));
        CAPTURE(c);
        CHECK(turbolbm::escape_string(in) == expected(c));
    }
    CHECK(turbolbm::escape_string(std::string(1, '\0')) == "\\u0000");
    CHECK(turbolbm::escape_string("\x01") == "\\u0001");
    CHECK(turbolbm::escape_string("\x1f") == "\\u001f");
    CHECK(turbolbm::escape_string("\x7f") == "\x7f");
    CHECK(turbolbm::escape_string("\xff") == "\xff");
}

TEST_CASE("escape_string: a mixed string and the empty string") {
    CHECK(turbolbm::escape_string("").empty());
    CHECK(turbolbm::escape_string("plain text 123") == "plain text 123");
    const std::string in = std::string("a\"b\\c\n\t\r\b\f") + std::string(1, '\0') + "\x01\x7f z\xC3\xA9";
    CHECK(turbolbm::escape_string(in) == "a\\\"b\\\\c\\n\\t\\r\\b\\f\\u0000\\u0001\x7f z\xC3\xA9");
    CHECK(turbolbm::escape_string("C:\\dir\\\"q\"") == "C:\\\\dir\\\\\\\"q\\\"");
}
