#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "model/gen_storage/storage_types.hpp"

namespace turbolbm::model {

struct StorageBuffer {
    std::string prefix;
    Elem elem;
    bool sr = false;
};

enum class F16sFault : std::uint8_t { none, store_truncate, load_flush_subnormal, software_corrupt, hardware_build_error, storage_round_trip_truncates };

enum class F16cFault : std::uint8_t { none, encode_ties_even, decode_flush_subnormal, storage_round_trip_truncates };

std::string accessor_section(std::span<const StorageBuffer> buffers, F16sVariant variant, F16sFault fault = F16sFault::none,
                             F16cFault f16c_fault = F16cFault::none);

std::string round_trip_function(const StorageBuffer& buffer, F16sVariant variant, F16sFault fault = F16sFault::none, F16cFault f16c_fault = F16cFault::none);

std::string_view variant_name(F16sVariant v);

}
