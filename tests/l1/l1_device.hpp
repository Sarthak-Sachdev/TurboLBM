#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#ifdef _WIN32
extern "C" __declspec(dllimport) void* __stdcall GetCurrentProcess(void);
extern "C" __declspec(dllimport) int __stdcall TerminateProcess(void* process, unsigned int exit_code);
#endif

#include "base/error.hpp"

#include "backend/backend.hpp"
#include "backend/cache.hpp"
#include "../common/test_devices.hpp"

namespace turbolbm::backend {

inline const std::filesystem::path& test_cache_root() {
    struct Holder {
        std::filesystem::path path;
        bool persistent = false;
        Holder() {
            std::string given;
#ifdef _MSC_VER
            char* env = nullptr;
            std::size_t len = 0;
            if (_dupenv_s(&env, &len, "TURBOLBM_TEST_CACHE_DIR") == 0 && env != nullptr) {
                given = env;
                std::free(env);
            }
#else
            if (const char* env = std::getenv("TURBOLBM_TEST_CACHE_DIR")) given = env;
#endif
            if (!given.empty()) {
                persistent = true;
                path = std::filesystem::absolute(given);
            } else {
                std::random_device rd;
                path = std::filesystem::temp_directory_path() / ("turbolbm-l1-cache-" + std::to_string(rd()) + std::to_string(rd()));
            }
            std::filesystem::create_directories(path);
            set_cache_dir(path);
        }
        ~Holder() {
            if (persistent) return;
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };
    static Holder holder;
    return holder.path;
}

class OpenWatchdog {
public:
    explicit OpenWatchdog(unsigned seconds = 300) : thread_([this, seconds] {
        std::unique_lock<std::mutex> lock(mutex_);
        if (cv_.wait_for(lock, std::chrono::seconds(seconds), [this] { return done_; })) return;
        std::fprintf(stderr, "device open stuck %u s\n", seconds);
        std::fflush(stderr);
#ifdef _WIN32
        TerminateProcess(GetCurrentProcess(), 97);
#else
        std::_Exit(97);
#endif
    }) {}
    OpenWatchdog(const OpenWatchdog&) = delete;
    OpenWatchdog& operator=(const OpenWatchdog&) = delete;
    ~OpenWatchdog() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool done_ = false;
    std::thread thread_;
};

inline Device& test_device() {
    static std::unique_ptr<Device> device = [] {
        test_cache_root();
        OpenWatchdog watchdog;
        std::string wanted = turbolbm_test::wanted_test_device();
        if (wanted.empty() && turbolbm_test::env_text("TURBOLBM_DEVICE") == "cpu") wanted = "cpu";
        const std::vector<DeviceInfo> all = enumerate();
        if (all.empty()) throw Error(ErrorKind::Device, "no OpenCL device found for the L1 tests");
        std::vector<const DeviceInfo*> picks;
        for (const DeviceInfo& d : all) {
            const bool match = wanted.empty() ? !d.is_cpu : wanted == "cpu" ? d.is_cpu : d.name.find(wanted) != std::string::npos;
            if (match) picks.push_back(&d);
        }
        if (wanted.empty()) {
            for (const DeviceInfo& d : all)
                if (d.is_cpu) picks.push_back(&d);
        } else if (picks.empty()) {
            throw Error(ErrorKind::InvalidArgument, "no device matches TURBOLBM_TEST_DEVICE=" + wanted);
        } else {
            picks.resize(1);
        }
        for (const DeviceInfo* pick : picks) {
            try {
                std::unique_ptr<Device> opened = Device::open(*pick);
                std::cout << "test device: " << pick->name << std::endl;
                return opened;
            } catch (const std::exception& e) {
                std::cerr << pick->name << ": " << e.what() << std::endl;
            }
        }
        std::cerr << "L1 tests cannot run: no usable device" << std::endl;
        std::exit(1);
    }();
    return *device;
}

inline std::filesystem::path fresh_cache_dir(const std::string& name) {
    const std::filesystem::path p = test_cache_root() / name;
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p);
    set_cache_dir(p);
    return p;
}

}
