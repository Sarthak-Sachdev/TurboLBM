#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "sim/core/blocks.hpp"

namespace turbolbm::sim {

struct ExchangeOp {
    std::uint32_t block = 0;
    enum Kind { pack, unpack, read, write, flush, host_wait } kind = pack;
    std::vector<std::pair<std::uint32_t, int>> deps;
};

void set_exchange_op_log(BlockGroup&, bool on);
const std::vector<ExchangeOp>& last_exchange_ops(const BlockGroup&);
void set_exchange_op_history(BlockGroup&, bool on);
const std::vector<std::vector<ExchangeOp>>& exchange_op_history(const BlockGroup&);

std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::byte>> pack_only(BlockGroup&, std::span<const std::string> names, const std::vector<std::pair<std::string, std::uint32_t>>& parity, bool finalisation);

}
