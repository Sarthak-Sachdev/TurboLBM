#pragma once

#include "api_cases.hpp"
#include "sim/api/support.hpp"
#include "sim/case/case.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <chrono>
#include <csignal>
#include <thread>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#undef near
#undef far

namespace turbolbm_case {

namespace fs = std::filesystem;
namespace ol = turbolbm;
namespace cs = turbolbm::sim::cases;
using turbolbm_api::catch_error;
using turbolbm_api::has;
using turbolbm_api::Thrown;

inline fs::path data_dir() { return fs::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "case"; }

inline std::string u8(const fs::path& p) { return turbolbm::sim::api::path_to_utf8(p); }

inline std::string read_text(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot read " << u8(p));
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
inline void write_text(const fs::path& p, const std::string& text) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary);
    REQUIRE_MESSAGE(out.good(), "cannot write " << u8(p));
    out << text;
}
inline std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> v;
    std::string cur;
    for (const char c : text) {
        if (c == '\n') {
            v.push_back(cur);
            cur.clear();
        } else if (c != '\r') {
            cur += c;
        }
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}
inline std::string join_lines(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& l : v) s += l + "\n";
    return s;
}
inline std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    for (std::size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
    return s;
}

struct Child {
    long code = -1;
    std::string out, err;
};

inline Child run_runner(const std::vector<std::wstring>& args, const fs::path& cwd, const fs::path& logdir) {
    Child r;
    std::error_code ec;
    fs::create_directories(logdir, ec);
    const fs::path fout = logdir / "stdout.txt", ferr = logdir / "stderr.txt";
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof sa;
    sa.bInheritHandle = TRUE;
    const auto open_w = [&](const fs::path& p) { return CreateFileW(p.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr); };
    HANDLE hout = open_w(fout), herr = open_w(ferr);
    HANDLE hin = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    REQUIRE(hout != INVALID_HANDLE_VALUE);
    REQUIRE(herr != INVALID_HANDLE_VALUE);
    REQUIRE(hin != INVALID_HANDLE_VALUE);
    STARTUPINFOW si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = hin;
    si.hStdOutput = hout;
    si.hStdError = herr;
    std::wstring cmd = L"\"" + fs::path(TURBOLBM_RUN_EXE).wstring() + L"\"";
    for (const std::wstring& a : args) cmd += L" \"" + a + L"\"";
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, cwd.c_str(), &si, &pi);
    REQUIRE_MESSAGE(ok, "cannot start " << TURBOLBM_RUN_EXE);
    const DWORD w = WaitForSingleObject(pi.hProcess, 600000);
    if (w != WAIT_OBJECT_0) TerminateProcess(pi.hProcess, 99);
    DWORD code = 99;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    CloseHandle(hout);
    CloseHandle(herr);
    CloseHandle(hin);
    CHECK_MESSAGE(w == WAIT_OBJECT_0, "turbolbm-run did not end within 600 s");
    r.code = static_cast<long>(code);
#else
    std::vector<std::string> words{TURBOLBM_RUN_EXE};
    for (const std::wstring& a : args) words.push_back(fs::path(a).string());
    std::vector<char*> argv;
    for (std::string& w : words) argv.push_back(w.data());
    argv.push_back(nullptr);
    const pid_t pid = fork();
    REQUIRE_MESSAGE(pid >= 0, "cannot start " << TURBOLBM_RUN_EXE);
    if (pid == 0) {
        const int in = open("/dev/null", O_RDONLY);
        const int out = open(fout.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        const int err = open(ferr.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (in < 0 || out < 0 || err < 0 || chdir(cwd.c_str()) != 0) _exit(127);
        dup2(in, 0);
        dup2(out, 1);
        dup2(err, 2);
        execv(argv[0], argv.data());
        _exit(127);
    }
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(600);
    int status = 0;
    pid_t ended = 0;
    while ((ended = waitpid(pid, &status, WNOHANG)) == 0 && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK_MESSAGE(ended == pid, "turbolbm-run did not end within 600 s");
    if (ended == 0) {
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
    }
    r.code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
    r.out = read_text(fout);
    r.err = read_text(ferr);
    return r;
}

}
