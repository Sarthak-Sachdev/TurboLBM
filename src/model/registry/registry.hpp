#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/celltype.hpp"

namespace turbolbm::model {

struct FieldSpec {
    std::string name;
    Elem elem = Elem::f32;
    FieldKind kind = FieldKind::scalar;
    std::uint32_t components = 1, copies = 1;
    std::string module;
    Mirror mirror = Mirror::device_only;
    HaloMode halo = HaloMode::none;
    std::uint32_t halo_width = 1;
    HaloShape halo_shape = HaloShape::faces;
    Persistence persistence = Persistence::checkpointed;
    std::optional<NeighbourRuleDecl> entries = std::nullopt;
    std::string initial = "";
    std::uint64_t capacity = 0;
};

std::uint32_t elem_bytes(Elem);

struct FieldRow {
    std::string name;
    Elem elem = Elem::f32;
    std::uint32_t components = 1, copies = 1;
    std::uint64_t bytes_per_cell = 0, bytes = 0;
};

struct MemoryReport {
    std::vector<FieldRow> rows;
    std::uint64_t cells_padded = 0, bytes_per_cell = 0, bytes = 0;
    bool index64 = false;
    std::uint32_t celltype_bits = 0, celltype_field_bits = 0;
    std::string text() const;
};

class FieldRegistry {
public:
    explicit FieldRegistry(BlockGeometry);
    void add(FieldSpec);
    const FieldSpec* find(std::string_view) const;
    std::span<const FieldSpec> fields() const;
    const BlockGeometry& block() const;
    std::uint64_t buffer_bytes(std::string_view field) const;
    std::uint64_t buffer_bytes(std::string_view field, const BlockGeometry& block) const;
    std::uint64_t footprint_bytes(const BlockGeometry& block) const;
    std::uint64_t bytes_per_cell() const;
    std::uint64_t footprint_bytes() const;
    void check_fits(std::uint64_t device_mem_bytes, std::uint64_t max_alloc_bytes = 0) const;
    std::uint64_t lagrangian_service_bytes(const BlockGeometry& block) const;
    MemoryReport report(const CelltypeLayout&) const;

private:
    BlockGeometry block_;
    std::vector<FieldSpec> fields_;
};

struct RaisedHalo { std::string field; std::uint32_t width; HaloShape shape; };
struct ModelRegistry {
    CelltypeLayout celltypes;
    FieldRegistry fields;
    std::vector<SetKinds> kinds;
    std::vector<RaisedHalo> raised;
};

ModelRegistry build_registry(const ActiveSet&, const ModelConfig&);
std::vector<std::string> core_input_classes(const ActiveSet&, std::string_view field);
void set_test_u_halo_width(std::uint32_t width);

}
