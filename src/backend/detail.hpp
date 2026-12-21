#pragma once

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/errors.hpp"

namespace turbolbm::backend::detail {

std::string error_name(std::int32_t code);

inline void check(cl_int code, const char* call) {
    if (code != CL_SUCCESS) throw DeviceError(call, code);
}

struct Ctx {
    DeviceInfo info;
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    std::atomic<std::uint64_t> to_device{0}, to_host{0}, copies{0}, maps{0}, map_bytes{0}, to_device_calls{0}, to_host_calls{0};

    Ctx() = default;
    Ctx(const Ctx&) = delete;
    Ctx& operator=(const Ctx&) = delete;
    ~Ctx() {
        if (context != nullptr) clReleaseContext(context);
    }
};

std::vector<std::string> failed_probes_on(Device& device);

}
