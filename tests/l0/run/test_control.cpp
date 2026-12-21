#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

#include "sim/core/run/control.hpp"
#include "../../common/text_util.hpp"

namespace fs = std::filesystem;
namespace run = turbolbm::sim::run;

namespace {

using turbolbm::test::fresh_dir;

void touch(const fs::path& p) { std::ofstream(p, std::ios::binary) << "stop\n"; }

volatile int g_hook_calls = 0;
volatile int g_hook_signal = 0;
void test_hook(int sig) {
    g_hook_calls = g_hook_calls + 1;
    g_hook_signal = sig;
}

volatile int g_prev_calls = 0;
void previous_handler(int) { g_prev_calls = g_prev_calls + 1; }

using Handler = void (*)(int);

}

TEST_CASE("STOP file") {
    const fs::path dir = fresh_dir("io24_stop_file");
    run::StopControl sc(dir);
    CHECK_FALSE(sc.poll());
    CHECK_FALSE(sc.poll());
    touch(dir / "STOP");
    REQUIRE(fs::exists(dir / "STOP"));
    CHECK(sc.poll());
    CHECK_FALSE(fs::exists(dir / "STOP"));

    touch(dir / "stop.txt");
    touch(dir / "STOPPED");
    run::StopControl sc2(dir);
    CHECK_FALSE(sc2.poll());
    CHECK(fs::exists(dir / "stop.txt"));
    CHECK(fs::exists(dir / "STOPPED"));

    run::StopControl sc3(dir / "not_there");
    CHECK_FALSE(sc3.poll());
}

TEST_CASE("signals") {
    const fs::path dir = fresh_dir("io24_signals");
    run::StopControl::set_abort_hook(&test_hook);
    g_hook_calls = 0;
    g_hook_signal = 0;
    g_prev_calls = 0;
    const Handler outer = std::signal(SIGINT, &previous_handler);
    REQUIRE(outer != SIG_ERR);
    {
        run::StopControl sc(dir);
        sc.install();
        CHECK_FALSE(sc.poll());
        std::raise(SIGINT);
        CHECK(sc.poll());
        CHECK(g_hook_calls == 0);
        CHECK(sc.poll());
        std::raise(SIGINT);
        CHECK(g_hook_calls == 1);
        CHECK(g_hook_signal == SIGINT);
        sc.uninstall();
    }
    const Handler restored = std::signal(SIGINT, SIG_DFL);
    CHECK(restored == &previous_handler);

    {
        run::StopControl sc(dir);
        sc.install();
        CHECK_FALSE(sc.poll());
        CHECK(g_hook_calls == 1);
        sc.uninstall();
    }
    const Handler restored2 = std::signal(SIGINT, outer == SIG_ERR ? SIG_DFL : outer);
    (void)restored2;
}

#ifdef SIGBREAK
TEST_CASE("signals Ctrl-Break") {
    const fs::path dir = fresh_dir("io24_sigbreak");
    run::StopControl::set_abort_hook(&test_hook);
    g_hook_calls = 0;
    g_hook_signal = 0;
    const Handler outer = std::signal(SIGBREAK, &previous_handler);
    REQUIRE(outer != SIG_ERR);
    {
        run::StopControl sc(dir);
        sc.install();
        CHECK_FALSE(sc.poll());
        std::raise(SIGBREAK);
        CHECK(sc.poll());
        CHECK(g_hook_calls == 0);
        std::raise(SIGBREAK);
        CHECK(g_hook_calls == 1);
        CHECK(g_hook_signal == SIGBREAK);
        sc.uninstall();
    }
    const Handler restored = std::signal(SIGBREAK, outer);
    CHECK(restored == &previous_handler);
}
#endif

TEST_CASE("stop takes effect at the end of the current chunk") {
    const std::uint64_t total = 1000, chunk = 100;
    for (const char* how : {"file", "signal"}) {
        INFO(how);
        const fs::path dir = fresh_dir(std::string("io24_chunk_") + how);
        run::StopControl::set_abort_hook(&test_hook);
        g_hook_calls = 0;
        run::StopControl sc(dir);
        sc.install();
        std::uint64_t step = 0;
        int chunks = 0, polls = 0;
        bool stopped = false;
        while (step < total) {
            const std::uint64_t n = std::min<std::uint64_t>(chunk, total - step);
            if (chunks == 2) {
                if (std::string(how) == "file") touch(dir / "STOP");
                else std::raise(SIGINT);
            }
            step += n;
            ++chunks;
            ++polls;
            if (sc.poll()) { stopped = true; break; }
        }
        sc.uninstall();
        CHECK(stopped);
        CHECK(step == 300);
        CHECK(chunks == 3);
        CHECK(polls == 3);
        CHECK(g_hook_calls == 0);
    }
    const fs::path dir = fresh_dir("io24_chunk_none");
    run::StopControl sc(dir);
    sc.install();
    std::uint64_t step = 0;
    while (step < 1000) {
        step += 100;
        CHECK_FALSE(sc.poll());
    }
    sc.uninstall();
    CHECK(step == 1000);
}

TEST_CASE("progress line") {
    turbolbm::sim::RunStats rs;
    rs.step = 500;
    rs.steps = 500;
    rs.cells = 98400;
    rs.wall_seconds = 4.0;
    rs.host_seconds = 0.124;
    CHECK(run::progress_line(500, 1000, rs, 4.0, 1200000) == "step 500/1000 | 12.3 MLUPS | elapsed 4.0 s | remaining 4.0 s | device 1.2 MB | host 3.1 %");

    turbolbm::sim::RunStats r2;
    r2.step = 250;
    r2.steps = 250;
    r2.cells = 120000;
    r2.wall_seconds = 3.0;
    r2.host_seconds = 0.09;
    CHECK(run::progress_line(250, 1000, r2, 3.0, 2500000) == "step 250/1000 | 10.0 MLUPS | elapsed 3.0 s | remaining 9.0 s | device 2.5 MB | host 3.0 %");

    turbolbm::sim::RunStats r3 = r2;
    r3.step = 1000;
    r3.steps = 1000;
    r3.wall_seconds = 12.0;
    r3.host_seconds = 0.6;
    CHECK(run::progress_line(1000, 1000, r3, 12.0, 2500000) == "step 1000/1000 | 10.0 MLUPS | elapsed 12.0 s | remaining 0.0 s | device 2.5 MB | host 5.0 %");

    turbolbm::sim::RunStats r0;
    r0.cells = 1000;
    const std::string l0 = run::progress_line(0, 1000, r0, 0.0, 0);
    CHECK(l0.rfind("step 0/1000 | ", 0) == 0);
    CHECK(l0.find("nan") == std::string::npos);
    CHECK(l0.find("inf") == std::string::npos);
    CHECK(l0.find("NaN") == std::string::npos);
    CHECK(l0.find("MLUPS") != std::string::npos);
}
