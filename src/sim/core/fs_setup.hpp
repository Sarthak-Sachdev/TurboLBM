#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "model/free_surface/init.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm::sim {

struct FsFields {
    std::vector<std::byte> celltype, fill_level, rho, u;
    std::vector<std::byte> mass, excess_mass;
    bool user_types = false;
};

bool fs_enabled(const model::ModelRegistry&);

std::string fs_lattice(const model::ActiveSet&);

double fs_sigma(const model::ModelConfig&, const model::ActiveSet&);

std::array<bool, 3> fs_infer_periodic(const model::ModelRegistry&, const std::array<std::uint32_t, 3>& dims, const std::vector<std::byte>& celltype);

model::fs::FsInitReport fs_run(const model::ModelRegistry&, const std::string& lattice, const std::array<std::uint32_t, 3>& dims, const std::array<bool, 3>& periodic, double sigma, FsFields& f,
                               bool skip_checks = false, model::fs::FsRepair repair = model::fs::FsRepair::demote);

FsFields fs_extract(const model::ModelRegistry&, const FsFields& g, const std::array<std::uint32_t, 3>& gdims, const std::array<std::uint32_t, 3>& lo, const std::array<std::uint32_t, 3>& size);
void fs_insert(const model::ModelRegistry&, FsFields& g, const std::array<std::uint32_t, 3>& gdims, const std::array<std::uint32_t, 3>& lo, const std::array<std::uint32_t, 3>& size, const FsFields& box);

}
