#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "model/assembler/interfaces.hpp"

namespace turbolbm::model {

enum class Primitive : std::uint8_t { load_in, load_out, write_in, store_out, refile };

struct CallArgs {
    std::string n = "n", xyz = "xyz", k = "k", parity, value = "value", pop = "pop", change = "change";
};

std::string primitive_call(std::string_view generator, const SetContext& ctx, Primitive, const CallArgs&);

}
