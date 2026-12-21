#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace turbolbm::sim::expr {

struct Program;

struct Compiled {
    std::shared_ptr<const Program> p;
    std::size_t components = 0;
};

Compiled compile(std::string_view text, const std::map<std::string, double>& constants, bool allow_xyz = true);

struct Point {
    double x = 0, y = 0, z = 0, t = 0;
};

void evaluate(const Compiled&, const Point&, std::span<double> out);

void fill(const Compiled&, std::array<std::uint32_t, 3> shape, double t_steps, std::span<float> out,
          std::optional<std::array<double, 3>> si_m_s_factor = {}, unsigned threads = 0);

void fill_mapped(const Compiled&, std::array<std::uint32_t, 3> shape,
                 std::array<double, 3> origin, std::array<double, 3> step,
                 std::array<std::uint32_t, 3> root_extents,
                 double t_steps, std::span<float> out,
                 std::optional<std::array<double, 3>> si_m_s_factor = {}, unsigned threads = 0);

}
