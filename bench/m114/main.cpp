#include <string>
#include <vector>

#include "sim/bench/m114.hpp"

int main(int argc, char** argv) {
    const std::vector<std::string> args(argv + (argc > 0 ? 1 : 0), argv + argc);
    return turbolbm::sim::bench::m114_main(args, turbolbm::sim::bench::Defaults{TURBOLBM_SOURCE_DIR "/modules", TURBOLBM_SOURCE_DIR});
}
