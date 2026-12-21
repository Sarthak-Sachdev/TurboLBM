#include <string>
#include <vector>

#include "sim/bench/bench.hpp"

int main(int argc, char** argv) {
    const std::vector<std::string> args(argv + (argc > 0 ? 1 : 0), argv + argc);
    return turbolbm::sim::bench::bench_main(args, turbolbm::sim::bench::Defaults{TURBOLBM_SOURCE_DIR "/modules", TURBOLBM_SOURCE_DIR});
}
