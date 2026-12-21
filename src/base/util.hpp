#pragma once

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace turbolbm {

inline std::string env_value(const char* name) {
    std::string out;
#ifdef _MSC_VER
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        out = buf;
        std::free(buf);
    }
#else
    if (const char* v = std::getenv(name)) out = v;
#endif
    return out;
}

inline std::string utf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

inline std::uint64_t round_up(std::uint64_t v, std::uint64_t m) { return (v + m - 1) / m * m; }

}
