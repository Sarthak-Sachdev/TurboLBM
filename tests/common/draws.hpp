#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <utility>
#include <vector>

namespace turbolbm_draws {

inline double uniform(std::mt19937& g) { return static_cast<double>(g()) * (1.0 / 4294967296.0); }

inline double normal(std::mt19937& g) {
    const double u1 = 1.0 - uniform(g), u2 = uniform(g);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
}

template <class T>
inline void shuffle(std::mt19937& g, std::vector<T>& v) {
    for (std::size_t i = v.size(); i > 1; --i) {
        const std::size_t j = static_cast<std::size_t>((static_cast<std::uint64_t>(g()) * i) >> 32);
        std::swap(v[i - 1], v[j]);
    }
}

}
