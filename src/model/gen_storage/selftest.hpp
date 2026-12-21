#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend.hpp"
#include "model/gen_storage/gen_storage.hpp"

namespace turbolbm::model {

struct F16sVector {
    std::string_view name;
    std::uint32_t input;
    std::uint16_t stored;
    std::uint32_t decoded;
    bool nan;
};

std::span<const F16sVector> f16s_vectors();

struct F16sSelfTest {
    F16sVariant variant;
    bool hardware_tried;
    std::vector<std::string> hardware_failures;
};

F16sSelfTest select_f16s_variant(backend::Device& device, F16sFault fault = F16sFault::none,
                                 F16sVariant requested = F16sVariant::hardware);

struct F16cVector {
    std::string_view name;
    std::uint32_t input;
    std::uint16_t stored;
    std::uint32_t decoded;
};

std::span<const F16cVector> f16c_vectors();

std::vector<std::string> f16c_self_test_failures(backend::Device& device, F16cFault fault = F16cFault::none);

void check_f16c(backend::Device& device, F16cFault fault = F16cFault::none);

}
