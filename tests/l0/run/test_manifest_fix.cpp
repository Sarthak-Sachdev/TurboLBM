#include <ostream>

#include <doctest/doctest.h>

#include <toml++/toml.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "base/error.hpp"
#include "sim/core/run/manifest.hpp"
#include "../../common/text_util.hpp"

namespace fs = std::filesystem;
namespace run = turbolbm::sim::run;

namespace {

using turbolbm::test::fresh_dir;

std::string read_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot open " << p.string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_bytes(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary);
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

toml::table load(const fs::path& dir) {
    const fs::path f = dir / "run_manifest.toml";
    REQUIRE(fs::exists(f));
    try {
        return toml::parse(read_bytes(f));
    } catch (const toml::parse_error& e) {
        FAIL("run_manifest.toml is not valid TOML: " << e.description());
    }
    return {};
}

template <class T>
T get(const toml::table& t, std::string_view table, std::string_view key) {
    const toml::table* tt = t.get_as<toml::table>(table);
    REQUIRE_MESSAGE(tt != nullptr, "missing table [" << table << "]");
    const toml::value<T>* v = tt->get_as<T>(key);
    REQUIRE_MESSAGE(v != nullptr, "missing or wrongly typed key " << table << "." << key);
    return v->get();
}

std::vector<std::string> names_in(const fs::path& dir) {
    std::vector<std::string> out;
    for (const auto& e : fs::directory_iterator(dir)) out.push_back(e.path().filename().string());
    std::sort(out.begin(), out.end());
    return out;
}

std::string sha(const std::string& s) { return run::sha256_hex(std::as_bytes(std::span<const char>(s.data(), s.size()))); }

template <class F>
std::string io25_message(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.what();
    } catch (...) {
        FAIL("threw something other than turbolbm::Error");
    }
    FAIL("expected a turbolbm::Error, none thrown");
    return {};
}

void write_ok(const fs::path& dir, const run::Manifest& m) {
    try {
        run::write_manifest(dir, m);
    } catch (const turbolbm::Error& e) {
        FAIL("write_manifest threw turbolbm::Error: " << std::string(e.what()));
    } catch (...) {
        FAIL("write_manifest threw something other than turbolbm::Error");
    }
}

const char kScriptLit[] = "print(\"cavity\")\r\nx = 1\0\xff\xfe\nend";
const std::string kScript(kScriptLit, sizeof(kScriptLit) - 1);
const char* const kScriptSha = "49f2da8cb58c1c7d895c67dee391f39a3fb94d2eda8f3a4efdeac481a9a1ccf2";
const std::string kKoreanName = "\xEC\xBC\x80\xEC\x9D\xB4\xEC\x8A\xA4.py";

}

TEST_CASE("Unicode paths and names") {
    const fs::path out = fresh_dir("io25_manifest_unicode") / fs::path(L"\uD55C\uAD6D\uC5B4");
    fs::create_directories(out);
    const fs::path script = out / fs::path(L"\uCF00\uC774\uC2A4.py");
    write_bytes(script, kScript);
    run::Manifest m;
    m.case_script = script;
    write_ok(out, m);
    const toml::table t = load(out);
    CHECK(get<std::string>(t, "case", "script") == kKoreanName);
    CHECK(get<std::string>(t, "case", "sha256") == kScriptSha);
    CHECK(fs::exists(out / "case" / fs::path(L"\uCF00\uC774\uC2A4.py")));
    CHECK(read_bytes(out / "case" / fs::path(L"\uCF00\uC774\uC2A4.py")) == kScript);
    run::Manifest bad = m;
    bad.status = "bogus";
    CHECK(io25_message([&] { run::write_manifest(out, bad); }).rfind("IO-25", 0) == 0);
    run::Manifest missing;
    missing.case_script = out / fs::path(L"\uC5C6\uC74C.py");
    CHECK(io25_message([&] { run::write_manifest(out, missing); }).rfind("IO-25", 0) == 0);
}

TEST_CASE("case script is copied once per run") {
    const fs::path dir = fresh_dir("io25_manifest_per_run");
    const fs::path script = dir / "script.py";
    const fs::path out = dir / "out";
    fs::create_directories(out);

    write_bytes(script, "version 1");
    run::Manifest m;
    m.case_script = script;
    m.started_utc = "2026-11-19T10:00:00Z";
    write_ok(out, m);
    CHECK(get<std::string>(load(out), "case", "sha256") == sha("version 1"));
    CHECK(read_bytes(out / "case" / "script.py") == "version 1");

    write_bytes(script, "version 2");
    m.started_utc = "2026-11-19T11:00:00Z";
    write_ok(out, m);
    CHECK(get<std::string>(load(out), "case", "sha256") == sha("version 2"));
    CHECK(read_bytes(out / "case" / "script.py") == "version 2");

    write_bytes(script, "version 3");
    m.status = "completed";
    m.ended_utc = "2026-11-19T11:30:00Z";
    write_ok(out, m);
    const toml::table t = load(out);
    CHECK(get<std::string>(t, "run", "status") == "completed");
    CHECK(get<std::string>(t, "case", "sha256") == sha("version 2"));
    CHECK(read_bytes(out / "case" / "script.py") == "version 2");

    CHECK(names_in(out / "case") == std::vector<std::string>{"script.py"});
    CHECK(names_in(out) == std::vector<std::string>{"case", "run_manifest.toml"});
}

TEST_CASE("source script is read only when the copy is made") {
    const fs::path dir = fresh_dir("io25_manifest_source_deleted");
    const fs::path script = dir / "script.py";
    const fs::path out = dir / "out";
    fs::create_directories(out);
    write_bytes(script, kScript);
    run::Manifest m;
    m.case_script = script;
    m.started_utc = "2026-11-19T10:00:00Z";
    write_ok(out, m);
    fs::remove(script);
    m.status = "completed";
    m.ended_utc = "2026-11-19T10:10:00Z";
    write_ok(out, m);
    const toml::table t = load(out);
    CHECK(get<std::string>(t, "run", "status") == "completed");
    CHECK(get<std::string>(t, "case", "sha256") == kScriptSha);
    CHECK(read_bytes(out / "case" / "script.py") == kScript);
    m.started_utc = "2026-11-19T12:00:00Z";
    CHECK(io25_message([&] { run::write_manifest(out, m); }).rfind("IO-25", 0) == 0);
}

TEST_CASE("replace is retried while the manifest is held open") {
    const fs::path dir = fresh_dir("io25_manifest_retry");
    run::Manifest m;
    m.status = "running";
    write_ok(dir, m);
    std::atomic<bool> held{false};
    std::thread holder([&] {
        std::ifstream in(dir / "run_manifest.toml", std::ios::binary);
        held = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        in.close();
    });
    struct Joiner {
        std::thread& t;
        ~Joiner() { if (t.joinable()) t.join(); }
    } joiner{holder};
    while (!held) std::this_thread::yield();
    m.status = "completed";
    m.last_step = 77;
    write_ok(dir, m);
    holder.join();
    const toml::table t = load(dir);
    CHECK(get<std::string>(t, "run", "status") == "completed");
    CHECK(get<std::int64_t>(t, "run", "last_step") == 77);
    CHECK(names_in(dir) == std::vector<std::string>{"run_manifest.toml"});
}

TEST_CASE("text and integers that TOML cannot hold") {
    const fs::path dir = fresh_dir("io25_manifest_utf8");
    run::Manifest m;
    run::DeviceRecord d;
    d.name = "Ger\xe4t";
    m.devices = {d};
    write_ok(dir, m);
    const toml::table t = load(dir);
    const toml::array* devs = t.get_as<toml::array>("device");
    REQUIRE(devs != nullptr);
    REQUIRE(devs->size() == 1);
    CHECK((*devs)[0].as_table()->get_as<std::string>("name")->get() == "Ger\xEF\xBF\xBD" "t");

    const fs::path dir2 = fresh_dir("io25_manifest_bigint");
    write_ok(dir2, run::Manifest{});
    const std::string before = read_bytes(dir2 / "run_manifest.toml");
    run::Manifest big;
    big.last_step = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1;
    const std::string msg = io25_message([&] { run::write_manifest(dir2, big); });
    CHECK(msg.rfind("IO-25", 0) == 0);
    CHECK(msg.find("last_step") != std::string::npos);
    CHECK(read_bytes(dir2 / "run_manifest.toml") == before);
    big.last_step = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    write_ok(dir2, big);
    CHECK(get<std::int64_t>(load(dir2), "run", "last_step") == std::numeric_limits<std::int64_t>::max());
}

TEST_CASE("a message with a control byte, DEL and an invalid byte reads back through the one escaper") {
    const fs::path dir = fresh_dir("io25_manifest_escape");
    run::Manifest m;
    m.message = std::string("ctl\x01") + "\x7f" + "del \"q\" back\\slash\b\f\t\n\r bad\xFF" + "end";
    write_ok(dir, m);
    const std::string text = read_bytes(dir / "run_manifest.toml");
    CHECK(text.find("\\u0001") != std::string::npos);
    CHECK(text.find("\\u007f") != std::string::npos);
    CHECK(text.find('\x7f') == std::string::npos);
    CHECK(text.find('\xFF') == std::string::npos);
    CHECK(text.find('\x01') == std::string::npos);
    const toml::table t = load(dir);
    CHECK(get<std::string>(t, "run", "message") == std::string("ctl\x01") + "\x7f" + "del \"q\" back\\slash\b\f\t\n\r bad\xEF\xBF\xBD" + "end");
}

TEST_CASE("the refusal names the body") {
    const fs::path dir = fresh_dir("io25_manifest_which_body");
    const run::Manifest good;
    run::Manifest b = good;
    b.model_table = "x = = 1\n";
    CHECK(io25_message([&] { run::write_manifest(dir, b); }).find("model") != std::string::npos);
    b = good;
    b.grid_table = "x = = 1\n";
    CHECK(io25_message([&] { run::write_manifest(dir, b); }).find("grid") != std::string::npos);
    b = good;
    b.blocks_table = "[[block]]\nindex = = 1\n";
    CHECK(io25_message([&] { run::write_manifest(dir, b); }).find("blocks") != std::string::npos);
    CHECK_FALSE(fs::exists(dir / "run_manifest.toml"));
}

TEST_CASE("a body may not create other tables") {
    const fs::path dir = fresh_dir("io25_manifest_foreign_tables");
    run::Manifest good;
    good.message = "first";
    write_ok(dir, good);
    const std::string before = read_bytes(dir / "run_manifest.toml");

    auto refused = [&](const run::Manifest& b) {
        CHECK(io25_message([&] { run::write_manifest(dir, b); }).rfind("IO-25", 0) == 0);
        CHECK(read_bytes(dir / "run_manifest.toml") == before);
    };
    run::Manifest b = good;
    b.model_table = "a = 1\n[extra]\nb = 2";
    refused(b);
    b = good;
    b.grid_table = "shape = [1, 1, 1]\n[other]\nc = 3\n";
    refused(b);
    b = good;
    b.blocks_table = "index = 0\nowned = [1, 1, 1]\n";
    refused(b);
    b = good;
    b.blocks_table = "[[block]]\nindex = 0\n\n[stray]\nk = 1\n";
    refused(b);
    CHECK(names_in(dir) == std::vector<std::string>{"run_manifest.toml"});
}
