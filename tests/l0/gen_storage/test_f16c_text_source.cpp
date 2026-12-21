#include <ostream>

#include <doctest/doctest.h>

#include <cctype>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "model/gen_storage/gen_storage.hpp"

using namespace turbolbm::model;

namespace {

std::string squeeze(const std::string& s) {
    std::string r;
    for (char c : s)
        if (!std::isspace(static_cast<unsigned char>(c))) r += c;
    return r;
}

std::string raw_tokens() {
    std::string file = __FILE__;
    for (char& c : file)
        if (c == '\\') c = '/';
    const std::string path = file.substr(0, file.find("tests/l0/gen_storage/")) + "src/model/gen_storage/f16c_soft.inc";
    std::ifstream in(path);
    std::string line, out;
    bool body = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("#define TURBOLBM_F16C_SOFT_", 0) == 0) {
            body = true;
            out += "\n";
            continue;
        }
        if (!body) continue;
        const bool cont = !line.empty() && line.back() == '\\';
        if (cont) line.pop_back();
        out += line + " ";
        if (!cont) body = false;
    }
    return out;
}

}

TEST_CASE("f16c device text equals the raw tokens of f16c_soft.inc") {
    const std::vector<StorageBuffer> b{{"st", Elem::f16c}};
    const std::string s = accessor_section(b, F16sVariant::hardware);
    const std::size_t from = s.find("static inline uint turbolbm_f16c_dec");
    const std::size_t to = s.find("typedef ushort st_t;");
    REQUIRE(from != std::string::npos);
    REQUIRE(to != std::string::npos);
    const std::string device = squeeze(s.substr(from, to - from));
    const std::string raw = raw_tokens();
    REQUIRE(raw.size() > 400);
    std::string joined;
    std::istringstream is(raw);
    std::string part;
    while (std::getline(is, part)) joined += squeeze(part);
    CHECK(device == joined);
    CHECK(device.find("CLZ(") != std::string::npos);
    CHECK(device.find("turbolbm_f16c_enc(constuintx)") != std::string::npos);
}
