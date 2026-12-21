#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace turbolbm::model::fs {

enum class FsKind : std::uint8_t { managed = 0, wall = 1, prescribed = 2 };

enum class FsRepair : std::uint8_t { demote = 0, promote = 1 };

struct FsInitGrid {
    std::array<std::uint32_t, 3> dims{};
    std::array<bool, 3> periodic{};
    std::string lattice;
    std::vector<FsKind> kind;
    std::vector<float> fill_level;
    std::vector<std::uint8_t> phase_in;
    std::vector<float> rho;
    std::vector<float> u;
    double sigma = 0.0;
    bool skip_repair_for_test = false;
    bool skip_checks_for_test = false;
    FsRepair repair = FsRepair::demote;
    std::vector<std::uint8_t> phase;
    std::vector<float> mass, excess_mass;
};

struct FsInitReport {
    std::uint64_t n_fluid = 0, n_interface = 0, n_gas = 0;
    std::uint64_t repaired = 0;
    std::uint64_t promoted = 0;
    double added_mass = 0.0;
    std::uint64_t clamped_input = 0;
    std::uint64_t snapped_cells = 0;
    double snapped_volume = 0.0;
    std::uint64_t no_fluid_neighbour = 0;
    std::array<std::int64_t, 3> warn_lo{-1, -1, -1}, warn_hi{-1, -1, -1};
    double sum_phi = 0.0;
    double m_tot = 0.0;
};

FsInitReport fs_initialise(FsInitGrid&);

std::string fs_init_warning(const FsInitReport&);

std::string fs_init_notice(const FsInitReport&);

}
