#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "model/registry/sparse.hpp"

namespace turbolbm::model {

struct HostWarning {
    std::string requirement, text;
    std::string subject = {};
};

struct SparseList {
    std::string field;
    std::vector<std::uint64_t> cells;
    SparseTable table;
    std::vector<std::byte> payload;
};

using FieldBytes = std::function<std::vector<std::byte>(std::string_view field)>;

struct UserList {
    std::string field;
    std::vector<std::uint64_t> cells;
    std::vector<std::byte> payload;
};

struct FinaliseInput {
    const ModuleRegistry& modules;
    const ActiveSet& active;
    const ModelRegistry& registry;
    const ModelConfig& config;
    std::span<const std::byte> celltype;
    FieldBytes field;
    std::vector<std::array<float, 3>> force_params{};
    std::vector<UserList> user_lists{};
};

struct FinaliseOutput {
    std::vector<std::byte> celltype;
    bool celltype_changed = false;
    std::vector<SparseList> sparse;
    std::vector<HostWarning> warnings;
    double u_max = 0.0;
};

FinaliseOutput host_finalise(const FinaliseInput&);

void force_checks(const FinaliseInput&, std::span<const std::byte> celltype, const std::function<const std::vector<std::byte>&(std::string_view)>& field,
                  std::vector<HostWarning>& warnings);

void thermal_checks(const FinaliseInput&, const std::function<const std::vector<std::byte>&(std::string_view)>& field, std::vector<HostWarning>& warnings);

void host_retag(const FinaliseInput&, std::vector<std::byte>& words, std::span<const std::uint64_t> cells);
std::map<std::string, std::vector<bool>> host_entries(const FinaliseInput&, std::span<const std::byte> words, std::span<const std::uint64_t> cells);
}
