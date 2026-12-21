#include <cmath>
#include <cstring>
#include <string>

#include "base/error.hpp"
#include "model/assembler/classes.hpp"
#include "model/lattice/lattice.hpp"
#include "model/program/host_finalise.hpp"

namespace turbolbm::model {

namespace {

std::string cell_text(const BlockGeometry& b, std::uint64_t flat) {
    const std::uint64_t nx = b.owned[0], ny = b.owned[1];
    return "(" + std::to_string(flat % nx) + ", " + std::to_string((flat / nx) % ny) + ", " + std::to_string(flat / (nx * ny)) + ")";
}

float load_f32(const std::vector<std::byte>& bytes, std::uint64_t i) {
    float v;
    std::memcpy(&v, bytes.data() + i * sizeof(float), sizeof(float));
    return v;
}

}

void force_checks(const FinaliseInput& in, std::span<const std::byte> celltype, const std::function<const std::vector<std::byte>&(std::string_view)>& field_cache,
                  std::vector<HostWarning>& warnings) {
    std::vector<const FieldDecl*> fields;
    for (const Module* m : in.active.modules)
        for (const FieldDecl& f : m->fields)
            if (f.force) fields.push_back(&f);
    if (fields.empty() && in.force_params.empty()) return;

    const SetDecl* set = nullptr;
    for (const Module* m : in.active.modules) {
        if (!m->sets.empty()) {
            set = &m->sets.front();
            break;
        }
    }
    if (set == nullptr) return;
    const bool two_d = turbolbm::lattice(set->lattice).dim == 2;

    const BlockGeometry& block = in.registry.fields.block();
    const CelltypeLayout& layout = in.registry.celltypes;
    const std::uint64_t cells_padded = block.cells_padded();
    const std::size_t width = elem_bytes(layout.elem());
    const ClassScope scope{in.modules, layout, in.registry.kinds};
    const CellClass updated = parse_class("updated(" + set->name + ")", scope, "", SrcPos{});

    std::vector<const std::vector<std::byte>*> data;
    for (const FieldDecl* f : fields) {
        data.push_back(&field_cache(f->name));
        if (data.back()->size() < 3ull * cells_padded * sizeof(float))
            throw Error(ErrorKind::InvalidArgument, "host_finalise: the buffer of '" + f->name + "' has " + std::to_string(data.back()->size()) + " bytes, " +
                                                        std::to_string(3ull * cells_padded * sizeof(float)) + " expected");
    }

    float base[3] = {0.0f, 0.0f, 0.0f};
    for (const auto& p : in.force_params)
        for (std::size_t a = 0; a < 3; ++a) base[a] = base[a] + p[a];
    const auto in_range = [](float fx, float fy, float fz) {
        const double m = std::sqrt(static_cast<double>(fx) * fx + static_cast<double>(fy) * fy + static_cast<double>(fz) * fz);
        return m > 0.0 && m < 1e-5;
    };
    const bool uniform_hit = in_range(base[0], base[1], base[2]);
    if (fields.empty() && !uniform_hit) return;

    std::vector<std::uint64_t> z_count(fields.size(), 0), z_first(fields.size(), 0);
    std::uint64_t count = 0, first = 0;
    std::uint32_t last_word = 0;
    bool last_updated = false, have_last = false;
    std::uint64_t flat = 0;
    for (std::uint32_t z = 0; z < block.owned[2]; ++z)
        for (std::uint32_t y = 0; y < block.owned[1]; ++y)
            for (std::uint32_t x = 0; x < block.owned[0]; ++x, ++flat) {
                const std::uint64_t i = block.owned_index(x, y, z);
                if (two_d)
                    for (std::size_t k = 0; k < fields.size(); ++k)
                        if (load_f32(*data[k], 2 * cells_padded + i) != 0.0f) {
                            if (z_count[k] == 0) z_first[k] = flat;
                            z_count[k] += 1;
                        }
                std::uint32_t w = 0;
                std::memcpy(&w, celltype.data() + i * width, width);
                if (!have_last || w != last_word) {
                    last_updated = matches(updated, layout, w);
                    last_word = w;
                    have_last = true;
                }
                if (!last_updated) continue;
                bool hit = uniform_hit;
                if (!fields.empty()) {
                    float F[3] = {base[0], base[1], base[2]};
                    for (std::size_t k = 0; k < fields.size(); ++k)
                        for (std::size_t a = 0; a < 3; ++a) F[a] = F[a] + load_f32(*data[k], a * cells_padded + i);
                    hit = in_range(F[0], F[1], F[2]);
                }
                if (hit) {
                    if (count == 0) first = flat;
                    count += 1;
                }
            }

    for (std::size_t k = 0; k < fields.size(); ++k)
        if (z_count[k] != 0)
            throw Error(ErrorKind::Configuration, "CORE-10: field '" + fields[k]->name + "' has a non-zero z component on a two-dimensional lattice in " +
                                                      std::to_string(z_count[k]) + " cell(s), first at " + cell_text(block, z_first[k]));
    if (count != 0)
        warnings.push_back(HostWarning{"CORE-11", "[CORE-11] force density: 0 < |f| < 1e-5 in " + std::to_string(count) + " cell(s), first at " + cell_text(block, first)});
}

}
