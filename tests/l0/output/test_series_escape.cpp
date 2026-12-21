#include <ostream>

#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "sim/bench/bench.hpp"
#include "sim/io/output/series.hpp"

namespace fs = std::filesystem;
namespace out = turbolbm::sim::out;

TEST_CASE("series: a name with control bytes, a quote and a backslash is written as valid JSON") {
    const fs::path dir = fs::path("test-output") / "io15_series_escape";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);

    const std::string raw_name = std::string("c\x01") + "t\t" + "q\"b\\" + "_0000000005.vtkhdf";
    {
        std::ofstream os(dir / "run.vtkhdf.series", std::ios::binary);
        os << "{\n  \"file-series-version\": \"1.0\",\n  \"files\": [\n    {\"name\": \"c\x01" "t\tq\\\"b\\\\_0000000005.vtkhdf\", \"time\": 5},\n"
              "    {\"name\": \"run_0000000050.vtkhdf\", \"time\": 50}\n  ]\n}\n";
    }
    out::FieldOutput fo(dir, "run", true, false);
    fo.drop_after(10);

    std::ifstream is(dir / "run.vtkhdf.series", std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
    REQUIRE_FALSE(text.empty());
    for (const char c : text) CHECK((static_cast<unsigned char>(c) >= 0x20 || c == '\n'));
    CHECK(text.find("\"name\": \"c\\u0001t\\tq\\\"b\\\\_0000000005.vtkhdf\"") != std::string::npos);
    const turbolbm::sim::bench::Json j = turbolbm::sim::bench::Json::parse(text);
    REQUIRE(j.at("files").size() == 1);
    CHECK(j.at("files").at(0).at("name").as_string() == raw_name);
    CHECK(j.at("files").at(0).at("time").as_number() == 5.0);
}
