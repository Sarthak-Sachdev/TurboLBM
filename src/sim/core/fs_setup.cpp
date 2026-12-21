#include "sim/core/fs_setup.hpp"

#include <algorithm>
#include <cstring>

#include "base/error.hpp"
#include "model/lattice/lattice.hpp"

namespace turbolbm::sim {

namespace {

using model::fs::FsKind;

std::uint32_t word_at(const std::vector<std::byte>& words, std::size_t width, std::size_t n) {
    std::uint32_t w = 0;
    std::memcpy(&w, words.data() + n * width, width);
    return w;
}

void put_word(std::vector<std::byte>& words, std::size_t width, std::size_t n, std::uint32_t w) { std::memcpy(words.data() + n * width, &w, width); }

std::vector<float> floats_of(const std::vector<std::byte>& b) {
    std::vector<float> v(b.size() / sizeof(float));
    if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}

std::vector<std::byte> bytes_of(const std::vector<float>& v) {
    std::vector<std::byte> b(v.size() * sizeof(float));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::size_t cells_of(const std::array<std::uint32_t, 3>& d) { return static_cast<std::size_t>(d[0]) * d[1] * d[2]; }

}

bool fs_enabled(const model::ModelRegistry& reg) { return reg.celltypes.find("phase") != nullptr && reg.fields.find("fill_level") != nullptr; }

std::string fs_lattice(const model::ActiveSet& active) {
    std::string first;
    for (const model::Module* m : active.modules)
        for (const model::SetDecl& s : m->sets) {
            if (s.name == "f") return s.lattice;
            if (first.empty()) first = s.lattice;
        }
    return first;
}

double fs_sigma(const model::ModelConfig& cfg, const model::ActiveSet& active) {
    const auto it = cfg.params.find("sigma");
    if (it != cfg.params.end() && !it->second.v.empty()) return it->second.v.front();
    for (const model::Module* m : active.modules)
        for (const model::ParamDecl& p : m->params)
            if (p.name == "sigma" && !p.def.empty()) return p.def.front();
    return 0.0;
}

std::array<bool, 3> fs_infer_periodic(const model::ModelRegistry& reg, const std::array<std::uint32_t, 3>& dims, const std::vector<std::byte>& celltype) {
    std::array<bool, 3> per{true, true, true};
    const model::BitGroup* kind = reg.celltypes.find("kind");
    if (kind == nullptr) return per;
    const std::size_t width = model::elem_bytes(reg.celltypes.elem());
    const std::uint32_t wall = kind->code("wall"), kmask = kind->mask();
    for (std::size_t a = 0; a < 3; ++a) {
        if (dims[a] < 2) continue;
        const std::size_t u = (a + 1) % 3, v = (a + 2) % 3;
        bool walls = true;
        for (const std::uint32_t at : {std::uint32_t{0}, dims[a] - 1})
            for (std::uint32_t j = 0; j < dims[u] && walls; ++j)
                for (std::uint32_t i = 0; i < dims[v] && walls; ++i) {
                    std::uint32_t c[3];
                    c[a] = at;
                    c[u] = j;
                    c[v] = i;
                    walls = (word_at(celltype, width, c[0] + static_cast<std::size_t>(dims[0]) * (c[1] + static_cast<std::size_t>(dims[1]) * c[2])) & kmask) == wall;
                }
        per[a] = !walls;
    }
    return per;
}

model::fs::FsInitReport fs_run(const model::ModelRegistry& reg, const std::string& lattice, const std::array<std::uint32_t, 3>& dims, const std::array<bool, 3>& periodic, double sigma, FsFields& f,
                               bool skip_checks, model::fs::FsRepair repair) {
    if (turbolbm::lattice(lattice).dim != 3)
        throw Error(ErrorKind::Configuration, "FS-1: the free-surface module needs a three-dimensional lattice, got '" + lattice + "'");
    const model::BitGroup* kind = reg.celltypes.find("kind");
    const model::BitGroup* phase = reg.celltypes.find("phase");
    const model::BitGroup* mark = reg.celltypes.find("mark");
    if (kind == nullptr || phase == nullptr || mark == nullptr) throw Error(ErrorKind::Internal, "free-surface initialisation: the registry has no cell-type group kind, phase or mark");
    const std::size_t width = model::elem_bytes(reg.celltypes.elem());
    const std::size_t N = cells_of(dims);
    if (f.celltype.size() != N * width || f.fill_level.size() != N * 4 || f.rho.size() != N * 4 || f.u.size() != 3 * N * 4)
        throw Error(ErrorKind::InvalidArgument, "free-surface initialisation: a field does not have the size of the grid (" + std::to_string(N) + " cells)");

    model::fs::FsInitGrid g;
    g.dims = dims;
    g.periodic = periodic;
    g.lattice = lattice;
    g.sigma = sigma;
    g.skip_checks_for_test = skip_checks;
    g.repair = repair;
    g.kind.resize(N);
    const std::uint32_t fluid = kind->code("fluid"), wall = kind->code("wall"), equilibrium = kind->code("equilibrium"), kmask = kind->mask();
    for (std::size_t n = 0; n < N; ++n) {
        const std::uint32_t k = word_at(f.celltype, width, n) & kmask;
        if (k == fluid) g.kind[n] = FsKind::managed;
        else if (k == wall) g.kind[n] = FsKind::wall;
        else if (k == equilibrium) g.kind[n] = FsKind::prescribed;
        else
            throw Error(ErrorKind::Configuration, "FS-51: the cell (" + std::to_string(n % dims[0]) + ", " + std::to_string((n / dims[0]) % dims[1]) + ", " + std::to_string(n / (static_cast<std::size_t>(dims[0]) * dims[1])) + ") has a core kind (moving wall or pressure boundary) that the free-surface module cannot manage");
    }
    g.fill_level = floats_of(f.fill_level);
    if (f.user_types) {
        g.phase_in.resize(N);
        for (std::size_t n = 0; n < N; ++n) g.phase_in[n] = static_cast<std::uint8_t>((word_at(f.celltype, width, n) & phase->mask()) >> phase->offset);
    }
    g.rho = floats_of(f.rho);
    g.u = floats_of(f.u);

    const model::fs::FsInitReport rep = model::fs::fs_initialise(g);

    const std::uint32_t clear = ~(phase->mask() | mark->mask());
    for (std::size_t n = 0; n < N; ++n) put_word(f.celltype, width, n, (word_at(f.celltype, width, n) & clear) | (static_cast<std::uint32_t>(g.phase[n]) << phase->offset));
    f.fill_level = bytes_of(g.fill_level);
    f.rho = bytes_of(g.rho);
    f.u = bytes_of(g.u);
    f.mass = bytes_of(g.mass);
    f.excess_mass = bytes_of(g.excess_mass);
    return rep;
}

namespace {

void extract_box(std::vector<std::byte>& box, const std::vector<std::byte>& whole, const std::array<std::uint32_t, 3>& gd, const std::array<std::uint32_t, 3>& lo, const std::array<std::uint32_t, 3>& size,
                 std::size_t eb, std::size_t comps) {
    const std::size_t NG = cells_of(gd), NB = cells_of(size);
    box.assign(NB * eb * comps, std::byte{0});
    for (std::size_t c = 0; c < comps; ++c)
        for (std::uint32_t z = 0; z < size[2]; ++z)
            for (std::uint32_t y = 0; y < size[1]; ++y) {
                const std::size_t gi = c * NG + (lo[0] + static_cast<std::size_t>(gd[0]) * (lo[1] + y + static_cast<std::size_t>(gd[1]) * (lo[2] + z)));
                const std::size_t bi = c * NB + static_cast<std::size_t>(size[0]) * (y + static_cast<std::size_t>(size[1]) * z);
                std::memcpy(box.data() + bi * eb, whole.data() + gi * eb, static_cast<std::size_t>(size[0]) * eb);
            }
}

void insert_box(std::vector<std::byte>& whole, const std::vector<std::byte>& box, const std::array<std::uint32_t, 3>& gd, const std::array<std::uint32_t, 3>& lo, const std::array<std::uint32_t, 3>& size,
                std::size_t eb, std::size_t comps) {
    const std::size_t NG = cells_of(gd), NB = cells_of(size);
    if (whole.size() != NG * eb * comps) whole.assign(NG * eb * comps, std::byte{0});
    for (std::size_t c = 0; c < comps; ++c)
        for (std::uint32_t z = 0; z < size[2]; ++z)
            for (std::uint32_t y = 0; y < size[1]; ++y) {
                const std::size_t gi = c * NG + (lo[0] + static_cast<std::size_t>(gd[0]) * (lo[1] + y + static_cast<std::size_t>(gd[1]) * (lo[2] + z)));
                const std::size_t bi = c * NB + static_cast<std::size_t>(size[0]) * (y + static_cast<std::size_t>(size[1]) * z);
                std::memcpy(whole.data() + gi * eb, box.data() + bi * eb, static_cast<std::size_t>(size[0]) * eb);
            }
}

}

FsFields fs_extract(const model::ModelRegistry& reg, const FsFields& g, const std::array<std::uint32_t, 3>& gdims, const std::array<std::uint32_t, 3>& lo, const std::array<std::uint32_t, 3>& size) {
    const std::size_t width = model::elem_bytes(reg.celltypes.elem());
    FsFields box;
    extract_box(box.celltype, g.celltype, gdims, lo, size, width, 1);
    extract_box(box.fill_level, g.fill_level, gdims, lo, size, 4, 1);
    extract_box(box.rho, g.rho, gdims, lo, size, 4, 1);
    extract_box(box.u, g.u, gdims, lo, size, 4, 3);
    return box;
}

void fs_insert(const model::ModelRegistry& reg, FsFields& g, const std::array<std::uint32_t, 3>& gdims, const std::array<std::uint32_t, 3>& lo, const std::array<std::uint32_t, 3>& size, const FsFields& box) {
    const std::size_t width = model::elem_bytes(reg.celltypes.elem());
    insert_box(g.celltype, box.celltype, gdims, lo, size, width, 1);
    insert_box(g.fill_level, box.fill_level, gdims, lo, size, 4, 1);
    insert_box(g.rho, box.rho, gdims, lo, size, 4, 1);
    insert_box(g.u, box.u, gdims, lo, size, 4, 3);
    insert_box(g.mass, box.mass, gdims, lo, size, 4, 1);
    insert_box(g.excess_mass, box.excess_mass, gdims, lo, size, 4, 1);
}

}
