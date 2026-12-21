#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

#include "base/error.hpp"
#include "sim/bench/internal.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <sys/resource.h>
#endif

namespace turbolbm::sim::bench::detail {

std::string read_text_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw Error(ErrorKind::Io, "cannot read " + p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_text_file(const fs::path& p, const std::string& text) {
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) throw Error(ErrorKind::Io, "cannot write " + p.string());
    out << text;
    if (!out) throw Error(ErrorKind::Io, "write failed: " + p.string());
}

void append_text_file(const fs::path& p, const std::string& text) {
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::app);
    if (!out) throw Error(ErrorKind::Io, "cannot append to " + p.string());
    out << text;
    out.flush();
    if (!out) throw Error(ErrorKind::Io, "write failed: " + p.string());
}

std::vector<Json> read_jsonl(const fs::path& p) {
    std::vector<Json> v;
    if (!fs::exists(p)) return v;
    std::istringstream in(read_text_file(p));
    std::string line;
    std::size_t n = 0;
    while (std::getline(in, line)) {
        ++n;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        try {
            v.push_back(Json::parse(line));
        } catch (const Error& e) {
            throw Error(ErrorKind::Io, p.string() + " line " + std::to_string(n) + ": " + e.what());
        }
    }
    return v;
}

std::string fmt(double v) {
    if (!(v == v)) return "";
    char buf[48];
    const auto r = std::to_chars(buf, buf + sizeof buf, v);
    return std::string(buf, r.ptr);
}

std::string csv_cell(const std::string& s) {
    if (s.find_first_of(",\"\n\r") == std::string::npos) return s;
    std::string o = "\"";
    for (const char c : s) {
        if (c == '"') o += '"';
        o += c;
    }
    return o + "\"";
}

std::string utc_now() {
    const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

std::int64_t utc_seconds(std::string_view s) {
    auto num = [&](std::size_t b, std::size_t n) -> std::int64_t {
        std::int64_t v = 0;
        for (std::size_t i = b; i < b + n; ++i) {
            if (i >= s.size() || s[i] < '0' || s[i] > '9') throw Error(ErrorKind::InvalidArgument, "bad UTC time '" + std::string(s) + "'");
            v = v * 10 + (s[i] - '0');
        }
        return v;
    };
    if (s.size() != 20) throw Error(ErrorKind::InvalidArgument, "bad UTC time '" + std::string(s) + "'");
    std::int64_t y = num(0, 4);
    const std::int64_t m = num(5, 2), d = num(8, 2), hh = num(11, 2), mm = num(14, 2), ss = num(17, 2);
    y -= m <= 2 ? 1 : 0;
    const std::int64_t era = (y >= 0 ? y : y - 399) / 400;
    const std::int64_t yoe = y - era * 400;
    const std::int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const std::int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const std::int64_t days = era * 146097 + doe - 719468;
    return days * 86400 + hh * 3600 + mm * 60 + ss;
}

std::string lower(std::string_view s) {
    std::string o(s);
    for (char& c : o)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return o;
}

std::vector<std::string> split(std::string_view s, char sep) {
    std::vector<std::string> out;
    std::size_t b = 0;
    for (;;) {
        const std::size_t e = s.find(sep, b);
        if (e == std::string_view::npos) {
            out.emplace_back(s.substr(b));
            return out;
        }
        out.emplace_back(s.substr(b, e - b));
        b = e + 1;
    }
}

std::string trim(std::string_view s) {
    std::size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return std::string(s.substr(b, e - b));
}

std::string new_invocation_id() {
    std::random_device rd;
    char buf[40];
    std::snprintf(buf, sizeof buf, "%08x%08x", static_cast<unsigned>(rd()), static_cast<unsigned>(rd()));
    return buf;
}

std::uint64_t host_peak_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof pmc;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return 0;
    return static_cast<std::uint64_t>(pmc.PeakWorkingSetSize);
#else
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<std::uint64_t>(ru.ru_maxrss) * 1024ull;
#endif
}

std::string run_capture(const std::string& command) {
#ifdef _WIN32
    FILE* p = _popen(("\"" + command + "\"").c_str(), "r");
#else
    FILE* p = popen(command.c_str(), "r");
#endif
    if (p == nullptr) return {};
    std::string out;
    char buf[512];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
#ifdef _WIN32
    _pclose(p);
#else
    pclose(p);
#endif
    return out;
}

std::string git_commit(const fs::path& repo, const fs::path& out) {
#ifdef _WIN32
    const char* quiet = " 2>nul";
#else
    const char* quiet = " 2>/dev/null";
#endif
    const std::string head = trim(run_capture("git -C \"" + repo.string() + "\" rev-parse --short=12 HEAD" + quiet));
    if (head.empty() || head.size() > 40) return "unknown";
    std::string pathspec;
    if (!out.empty()) {
        std::error_code ec;
        const fs::path rel = fs::relative(fs::weakly_canonical(out, ec), fs::weakly_canonical(repo, ec), ec);
        const std::string r = rel.generic_string();
        if (!ec && !r.empty() && r != "." && r.rfind("..", 0) != 0) pathspec = " -- . \":(exclude)" + r + "\"";
    }
    const std::string dirty = trim(run_capture("git -C \"" + repo.string() + "\" status --porcelain" + pathspec + quiet));
    return dirty.empty() ? head : head + "+dirty";
}

std::string turbolbm_version(const fs::path& repo) {
    try {
        const std::string text = read_text_file(repo / "CMakeLists.txt");
        const std::size_t p = text.find("project(");
        if (p == std::string::npos) return "unknown";
        const std::size_t v = text.find("VERSION", p);
        const std::size_t e = text.find(')', p);
        if (v == std::string::npos || e == std::string::npos || v > e) return "unknown";
        std::size_t b = v + 7;
        while (b < e && text[b] == ' ') ++b;
        std::size_t f = b;
        while (f < e && text[f] != ' ') ++f;
        return text.substr(b, f - b);
    } catch (const Error&) {
        return "unknown";
    }
}

std::string compiler_text() {
#if defined(__clang__)
    return std::string("clang ") + __clang_version__;
#elif defined(_MSC_VER)
    return "msvc " + std::to_string(_MSC_VER);
#elif defined(__GNUC__)
    return "gcc " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__);
#else
    return "unknown";
#endif
}

std::uint64_t Options::get_u(const std::string& k, std::uint64_t def) const {
    const auto it = kv.find(k);
    if (it == kv.end()) return def;
    std::uint64_t v = 0;
    const auto r = std::from_chars(it->second.data(), it->second.data() + it->second.size(), v);
    if (r.ec != std::errc() || r.ptr != it->second.data() + it->second.size()) throw Error(ErrorKind::InvalidArgument, "option --" + k + ": '" + it->second + "' is not a whole number");
    return v;
}

double Options::get_d(const std::string& k, double def) const {
    const auto it = kv.find(k);
    if (it == kv.end()) return def;
    double v = 0.0;
    const auto r = std::from_chars(it->second.data(), it->second.data() + it->second.size(), v);
    if (r.ec != std::errc() || r.ptr != it->second.data() + it->second.size()) throw Error(ErrorKind::InvalidArgument, "option --" + k + ": '" + it->second + "' is not a number");
    return v;
}

bool parse_options(std::span<const std::string> args, std::size_t from, std::initializer_list<const char*> allowed, Options& out) {
    for (std::size_t i = from; i < args.size(); i += 2) {
        const std::string& a = args[i];
        if (a.size() < 3 || a[0] != '-' || a[1] != '-') {
            std::cerr << "turbolbm_bench: unexpected argument '" << a << "'\n";
            return false;
        }
        const std::string name = a.substr(2);
        bool known = false;
        for (const char* k : allowed) known = known || name == k;
        if (!known) {
            std::cerr << "turbolbm_bench: unknown option '" << a << "'\n";
            return false;
        }
        if (i + 1 >= args.size()) {
            std::cerr << "turbolbm_bench: option '" << a << "' needs a value\n";
            return false;
        }
        out.kv[name] = args[i + 1];
    }
    return true;
}

}
