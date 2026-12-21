#include "support.hpp"

#include <filesystem>
#include <fstream>
#include <string>

using namespace turbolbm::model;
using turbolbm_test::expect_error;

namespace {

Module parse_text(const std::string& param_lines) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "turbolbm-param-range-keys";
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "module.toml", std::ios::binary);
        out << "[module]\nname = \"range.keys\"\n\n[[param]]\nname = \"omega\"\ntype = \"f32\"\n" << param_lines;
    }
    return parse_manifest(dir / "module.toml");
}

}

TEST_CASE("range_open without range is E_MANIFEST") {
    const auto e = expect_error([] { parse_text("range_open = true\n"); });
    CHECK((e.code() == ErrorCode::E_MANIFEST));
    CHECK(e.module() == "range.keys");
}

TEST_CASE("range_open must be a boolean") {
    const auto e = expect_error([] { parse_text("range = [0.0, 2.0]\nrange_open = \"yes\"\n"); });
    CHECK((e.code() == ErrorCode::E_MANIFEST));
    CHECK(e.module() == "range.keys");
}

TEST_CASE("range_open = false accepts a default equal to a bound; true refuses it") {
    for (const char* d : {"0.0", "2.0"}) {
        INFO("default " << d);
        const Module m = parse_text(std::string("range = [0.0, 2.0]\nrange_open = false\ndefault = ") + d + "\n");
        REQUIRE(m.params.size() == 1);
        CHECK_FALSE(m.params[0].range_open);
        REQUIRE(m.params[0].def.size() == 1);
        const auto e = expect_error([&] { parse_text(std::string("range = [0.0, 2.0]\nrange_open = true\ndefault = ") + d + "\n"); });
        CHECK((e.code() == ErrorCode::E_MANIFEST));
    }
}
