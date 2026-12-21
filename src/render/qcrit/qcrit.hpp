#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "render/core/block_renderer.hpp"

namespace turbolbm::render {

class QExchange {
public:
    explicit QExchange(std::span<const std::unique_ptr<BlockRenderer>> blocks);
    void run(std::span<const std::unique_ptr<BlockRenderer>> blocks);

private:
    struct Pair {
        std::size_t from = 0, to = 0;
        std::uint64_t src = 0, dst = 0, cells = 0;
    };
    std::vector<Pair> pairs_;
};

struct QBox {
    std::array<int, 3> lo{};
    std::array<std::uint32_t, 3> n{};
};
QBox q_box(const BlockInputs&);

}
