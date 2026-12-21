#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#include "sim/core/driver.hpp"

namespace turbolbm::sim::run {

enum class StopReason { none, signal, file };

class StopControl {
public:
    explicit StopControl(std::filesystem::path output_dir);
    void install();
    void uninstall();
    bool poll();
    StopReason reason() const;
    static void set_abort_hook(void (*)(int));

private:
    std::filesystem::path dir_;
    StopReason reason_ = StopReason::none;
};

std::string progress_line(std::uint64_t step, std::uint64_t total, const RunStats&, double elapsed_s, std::uint64_t device_bytes);

}
