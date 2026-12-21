#include <algorithm>
#include <limits>
#include <sstream>

#include "base/error.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm::model {

namespace {
std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a)
        throw Error(ErrorKind::InvalidArgument, "memory size does not fit in 64 bits");
    return a * b;
}
}

MemoryReport FieldRegistry::report(const CelltypeLayout& layout) const {
    MemoryReport r;
    const std::uint64_t cells = block_.cells_padded();
    for (const FieldSpec& f : fields_) {
        FieldRow row;
        row.name = f.name;
        row.elem = f.elem;
        row.components = f.components;
        row.copies = f.copies;
        const bool per_cell_bytes = f.kind != FieldKind::sparse && f.kind != FieldKind::lagrangian;
        row.bytes_per_cell = per_cell_bytes ? mul(mul(elem_bytes(f.elem), f.components), f.copies) : 0;
        row.bytes = f.kind == FieldKind::lagrangian ? mul(mul(mul(elem_bytes(f.elem), f.components), f.copies), f.capacity) : mul(row.bytes_per_cell, cells);
        r.bytes_per_cell += row.bytes_per_cell;
        r.bytes += row.bytes;
        r.rows.push_back(std::move(row));
    }
    if (const std::uint64_t services = lagrangian_service_bytes(block_); services > 0) {
        FieldRow row;
        row.name = "particle services";
        row.elem = Elem::u8;
        row.bytes = services;
        r.bytes += services;
        r.rows.push_back(std::move(row));
    }
    r.cells_padded = cells;
    r.index64 = block_.index64();
    r.celltype_bits = layout.bits_used();
    r.celltype_field_bits = 8 * elem_bytes(layout.elem());
    return r;
}

std::string MemoryReport::text() const {
    std::ostringstream o;
    o << "field                 comps copies bytes/cell bytes\n";
    for (const FieldRow& r : rows) {
        std::string n = r.name;
        n.resize(std::max<std::size_t>(n.size(), 20), ' ');
        o << n << "  " << r.components << "  " << r.copies << "  " << r.bytes_per_cell << "  " << r.bytes << "\n";
    }
    o << "total: " << bytes_per_cell << " bytes per cell, " << bytes << " bytes, " << cells_padded << " padded cells, "
      << (index64 ? "64-bit" : "32-bit") << " index\n";
    o << "cell type: " << celltype_bits << " of " << celltype_field_bits << " bits used\n";
    return o.str();
}

}
