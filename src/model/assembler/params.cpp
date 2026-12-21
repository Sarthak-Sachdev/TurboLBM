#include "model/assembler/params.hpp"

#include <cmath>
#include <format>

namespace turbolbm::model {

std::string float_literal(float v) {
    const std::string sign = std::signbit(v) ? "-" : "";
    return sign + "0x" + std::format("{:a}", std::fabs(v)) + "f";
}

}
