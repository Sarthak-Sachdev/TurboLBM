#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace turbolbm::sim::out {

struct ParticleAttribute {
    std::string name;
    std::uint32_t components = 1;
    std::variant<std::vector<float>, std::vector<std::int64_t>, std::vector<std::uint8_t>> values;
};

struct ParticleSnapshot {
    std::uint64_t step = 0;
    std::vector<std::array<float, 3>> points;
    std::vector<ParticleAttribute> attributes;
};

class ParticleOutput {
public:
    ParticleOutput(std::filesystem::path dir, std::string name, bool vtkhdf, bool legacy);
    ~ParticleOutput();
    ParticleOutput(ParticleOutput&&) noexcept;
    ParticleOutput& operator=(ParticleOutput&&) noexcept;
    void drop_after(std::uint64_t step);
    void write(const ParticleSnapshot&);
    void write_series();

private:
    struct State;
    std::unique_ptr<State> state_;
};

}
