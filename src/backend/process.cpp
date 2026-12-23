#include <cstdlib>
#include <mutex>

#include "backend/backend.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <filesystem>
#include <string>
#include <system_error>
#endif

namespace turbolbm::backend {

namespace {

#ifdef _WIN32
void preload_icd_tbb() {
    HKEY key = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Khronos\\OpenCL\\Vendors", 0, KEY_READ, &key) != ERROR_SUCCESS) return;
    DWORD max_name = 0;
    if (RegQueryInfoKeyW(key, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &max_name, nullptr, nullptr, nullptr) == ERROR_SUCCESS) {
        std::wstring name(static_cast<std::size_t>(max_name) + 1, L'\0');
        for (DWORD i = 0;; ++i) {
            DWORD len = max_name + 1;
            const LONG rc = RegEnumValueW(key, i, name.data(), &len, nullptr, nullptr, nullptr, nullptr);
            if (rc == ERROR_NO_MORE_ITEMS) break;
            if (rc != ERROR_SUCCESS) continue;
            try {
                const std::filesystem::path icd(std::wstring(name.data(), len));
                if (!icd.is_absolute() || !icd.has_parent_path()) continue;
                const std::filesystem::path tbb = icd.parent_path() / L"tbb12.dll";
                std::error_code ec;
                if (!std::filesystem::is_regular_file(tbb, ec) || ec) continue;
                LoadLibraryExW(tbb.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            } catch (...) {
            }
        }
    }
    RegCloseKey(key);
}
#endif

}

void prepare_process() {
    static std::once_flag once;
#ifdef _WIN32
    std::call_once(once, preload_icd_tbb);
#else
    // PoCL's default work-group method never finishes compiling the wall-force kernel (seen with PoCL 7.2).
    // Set it before the first OpenCL call: PoCL's threads read the environment when they start.
    std::call_once(once, [] { setenv("POCL_WORK_GROUP_METHOD", "cbs", 0); });
#endif
}

}
