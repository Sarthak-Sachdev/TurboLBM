#include "model/registry/registry.hpp"

#include <limits>
#include <map>

#include "base/error.hpp"

namespace turbolbm::model {

std::uint32_t elem_bytes(Elem e) {
    switch (e) {
        case Elem::u8: return 1;
        case Elem::f16s: case Elem::f16c: case Elem::u16: return 2;
        case Elem::f32: case Elem::u32: case Elem::i32: return 4;
        case Elem::f64: case Elem::i64: case Elem::u64: return 8;
    }
    throw Error(ErrorKind::InvalidArgument, "unknown element type");
}

namespace {

std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a)
        throw Error(ErrorKind::InvalidArgument, "memory size does not fit in 64 bits");
    return a * b;
}

std::uint64_t per_cell(const FieldSpec& f) { return mul(mul(elem_bytes(f.elem), f.components), f.copies); }

}

FieldRegistry::FieldRegistry(BlockGeometry b) : block_(std::move(b)) {}

void FieldRegistry::add(FieldSpec f) {
    if (f.components == 0 || f.copies == 0)
        throw Error(ErrorKind::InvalidArgument, "field '" + f.name + "': components and copies must be at least 1");
    if (const FieldSpec* old = find(f.name))
        throw AssemblyError(ErrorCode::E_CONFLICT, "ARCH-8", f.module, SrcPos{},
                            "field '" + f.name + "' is declared by modules '" + old->module + "' and '" + f.module + "'");
    fields_.push_back(std::move(f));
}

const FieldSpec* FieldRegistry::find(std::string_view name) const {
    for (const FieldSpec& f : fields_)
        if (f.name == name) return &f;
    return nullptr;
}

std::span<const FieldSpec> FieldRegistry::fields() const { return fields_; }

const BlockGeometry& FieldRegistry::block() const { return block_; }

std::uint64_t FieldRegistry::buffer_bytes(std::string_view field) const { return buffer_bytes(field, block_); }

std::uint64_t FieldRegistry::footprint_bytes() const { return footprint_bytes(block_); }

std::uint64_t FieldRegistry::footprint_bytes(const BlockGeometry& block) const {
    std::uint64_t n = mul(bytes_per_cell(), block.cells_padded());
    for (const FieldSpec& f : fields_)
        if (f.kind == FieldKind::lagrangian) n += mul(mul(mul(elem_bytes(f.elem), f.components), f.copies), f.capacity);
    return n + lagrangian_service_bytes(block);
}

std::uint64_t FieldRegistry::lagrangian_service_bytes(const BlockGeometry& block) const {
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> sets;
    for (const FieldSpec& f : fields_) {
        if (f.kind != FieldKind::lagrangian) continue;
        auto& s = sets[f.name.substr(0, f.name.find(':'))];
        s.first += mul(mul(mul(elem_bytes(f.elem), f.components), f.copies), f.capacity);
        s.second = f.capacity;
    }
    std::uint64_t n = 0;
    for (const auto& [name, s] : sets) n += s.first + mul(12, s.second) + mul(8, block.cells_padded());
    return n;
}

std::uint64_t FieldRegistry::buffer_bytes(std::string_view field, const BlockGeometry& block) const {
    const FieldSpec* f = find(field);
    if (f == nullptr) throw Error(ErrorKind::InvalidArgument, "unknown field '" + std::string(field) + "'");
    if (f->kind == FieldKind::sparse)
        throw Error(ErrorKind::InvalidArgument, "field '" + f->name + "' is sparse: its buffers are sized by the number of entries");
    if (f->kind == FieldKind::lagrangian) return mul(mul(elem_bytes(f->elem), f->components), f->capacity);
    return mul(mul(elem_bytes(f->elem), f->components), block.cells_padded());
}

std::uint64_t FieldRegistry::bytes_per_cell() const {
    std::uint64_t n = 0;
    for (const FieldSpec& f : fields_)
        if (f.kind != FieldKind::sparse && f.kind != FieldKind::lagrangian) n += per_cell(f);
    return n;
}

void FieldRegistry::check_fits(std::uint64_t device_mem_bytes, std::uint64_t max_alloc_bytes) const {
    const std::uint64_t need = footprint_bytes();
    if (need > device_mem_bytes)
        throw Error(ErrorKind::Configuration, "[MEM-18] the model needs " + std::to_string(need) + " bytes, the device has " +
                                                  std::to_string(device_mem_bytes) + " bytes available");
    if (max_alloc_bytes == 0) return;
    for (const FieldSpec& f : fields_) {
        if (f.kind == FieldKind::sparse) continue;
        const std::uint64_t b = mul(buffer_bytes(f.name), f.copies);
        if (b > max_alloc_bytes)
            throw Error(ErrorKind::Configuration, "[MEM-18] field '" + f.name + "' needs a single buffer of " + std::to_string(b) +
                                                      " bytes, above the device limit of " + std::to_string(max_alloc_bytes) + " bytes");
    }
}

}
