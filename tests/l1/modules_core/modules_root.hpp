#pragma once

#include <cstdlib>
#include <filesystem>

namespace turbolbm_m08 {

inline std::filesystem::path modules_root() {
    std::filesystem::path p = std::filesystem::path(TURBOLBM_SOURCE_DIR) / "modules";
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, "TURBOLBM_MODULES_DIR") == 0 && env != nullptr) {
        p = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv("TURBOLBM_MODULES_DIR")) p = env;
#endif
    return p;
}

}
