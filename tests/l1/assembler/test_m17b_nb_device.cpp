#include <doctest/doctest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "m17b_rig.hpp"

using namespace turbolbm_m17b;

namespace {

const char* kFragment =
    "int m17b_cnt = 0, m17b_sx = 0, m17b_sy = 0, m17b_sz = 0;\n"
    "for (int k = 1; k < Q; k++) {\n"
    "    const celltype_t m17b_t = FIELD_READ(celltype, nb[k]);\n"
    "    if (CELL_KIND(m17b_t) == KIND_WALL || CELL_KIND(m17b_t) == KIND_MOVING_WALL || CELL_KIND(m17b_t) == KIND_PRESSURE) {\n"
    "        m17b_cnt = m17b_cnt + 1;\n"
    "        m17b_sx = m17b_sx + CX[k];\n"
    "        m17b_sy = m17b_sy + CY[k];\n"
    "        m17b_sz = m17b_sz + CZ[k];\n"
    "    }\n"
    "}\n"
    "FIELD_WRITE(m17b_cnt_f, n, (float)m17b_cnt);\n"
    "FIELD_WRITE(m17b_sx_f, n, (float)m17b_sx);\n"
    "FIELD_WRITE(m17b_sy_f, n, (float)m17b_sy);\n"
    "FIELD_WRITE(m17b_sz_f, n, (float)m17b_sz);\n";

const char* kToml =
    "[module]\nname = \"test.nbcount\"\n\n"
    "[[field]]\nname = \"m17b_cnt_f\"\nelement = \"f32\"\nkind = \"scalar\"\n\n"
    "[[field]]\nname = \"m17b_sx_f\"\nelement = \"f32\"\nkind = \"scalar\"\n\n"
    "[[field]]\nname = \"m17b_sy_f\"\nelement = \"f32\"\nkind = \"scalar\"\n\n"
    "[[field]]\nname = \"m17b_sz_f\"\nelement = \"f32\"\nkind = \"scalar\"\n\n"
    "[[fragment]]\nstage = \"observe\"\nset = \"f\"\nfile = \"count.clh\"\nflavours = [\"writing\"]\n"
    "reads = [\"celltype\", \"nb\"]\nwrites = [\"m17b_cnt_f\", \"m17b_sx_f\", \"m17b_sy_f\", \"m17b_sz_f\"]\n\n"
    "[[uses]]\nfield = \"celltype\"\nwhere = \"lattice(f)\"\n";

constexpr float kSentinel = -777.0f;

struct LatCase {
    const char* module;
    int dim;
    std::array<std::uint32_t, 3> owned;
};

bool in_lattice(int dim, int q, int dx, int dy, int dz) {
    if (dx == 0 && dy == 0 && dz == 0) return false;
    if (dim == 2) return dz == 0;
    const int s = std::abs(dx) + std::abs(dy) + std::abs(dz);
    return q == 19 ? s <= 2 : true;
}

struct Expected {
    std::vector<float> cnt, sx, sy, sz;
};

}

TEST_CASE("nb on the device: wall-like neighbour count and signed link sums equal the host values at every owned cell, periodic wrap on all faces") {
    const ParsedModule pm(kToml, {{"count.clh", kFragment}});
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(pm.module);

    const LatCase lats[] = {{"lattice.d2q9", 2, {24, 20, 1}}, {"lattice.d3q19", 3, {12, 10, 8}}, {"lattice.d3q27", 3, {8, 6, 4}}};
    const int qs[] = {9, 19, 27};
    for (std::size_t li = 0; li < 3; ++li) {
        const LatCase& L = lats[li];
        for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
            INFO(L.module << " " << (wall == md::WallMode::one_step ? "one_step" : "implicit"));
            md::ModelConfig cfg;
            cfg.modules = {L.module, "streaming.inplace", "boundary.wall", "collision.srt", "output.fields", "test.nbcount"};
            cfg.storage["f"] = md::Elem::f32;
            cfg.wall = wall;
            cfg.f16s = md::F16sVariant::software;
            cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
            cfg.block = md::BlockGeometry{L.owned, {false, false, false}, 0};
            cfg.derived_outputs = {"rho", "u"};
            cfg.params["omega"] = md::ParamValue{{1.7}, false};

            Rig r(reg, cfg);
            const std::uint32_t nx = L.owned[0], ny = L.owned[1], nz = L.owned[2];
            const std::size_t n_cells = static_cast<std::size_t>(nx) * ny * nz;

            const md::BitGroup* kind = r.built.registry.celltypes.find("kind");
            REQUIRE(kind != nullptr);
            const std::uint32_t code[5] = {kind->code("fluid"), kind->code("wall"), kind->code("moving_wall"), kind->code("pressure"), kind->code("equilibrium")};
            std::vector<int> cls(n_cells);
            std::mt19937 g(20261118);
            for (std::size_t n = 0; n < n_cells; ++n) {
                const double u = turbolbm_m09b::uniform(g);
                cls[n] = u < 0.6 ? 0 : u < 0.7 ? 1 : u < 0.8 ? 2 : u < 0.9 ? 3 : 4;
            }
            const auto wall_like = [&](std::size_t n) { return cls[n] >= 1 && cls[n] <= 3; };

            const std::size_t w = md::elem_bytes(r.built.registry.celltypes.elem());
            std::vector<std::byte> ct(n_cells * w);
            for (std::size_t n = 0; n < n_cells; ++n) std::memcpy(&ct[n * w], &code[cls[n]], w);
            r.drv.write_field("celltype", ct);
            r.drv.write_field("rho", bytes_of_floats(std::vector<float>(n_cells, 1.0f)));
            const md::FieldSpec* u = r.built.registry.fields.find("u");
            REQUIRE(u != nullptr);
            r.drv.write_field("u", bytes_of_floats(std::vector<float>(static_cast<std::size_t>(u->components) * n_cells, 0.0f)));
            r.drv.setup();
            for (const char* f : {"m17b_cnt_f", "m17b_sx_f", "m17b_sy_f", "m17b_sz_f"}) r.drv.write_field(f, bytes_of_floats(std::vector<float>(n_cells, kSentinel)));
            r.drv.run(1, "writing");

            Expected e;
            e.cnt.assign(n_cells, kSentinel);
            e.sx = e.sy = e.sz = e.cnt;
            std::size_t with_wall_neighbour = 0, face_cells = 0, wrapped = 0;
            for (std::uint32_t z = 0; z < nz; ++z)
                for (std::uint32_t y = 0; y < ny; ++y)
                    for (std::uint32_t x = 0; x < nx; ++x) {
                        const std::size_t n = x + static_cast<std::size_t>(nx) * (y + static_cast<std::size_t>(ny) * z);
                        if (wall_like(n)) continue;
                        int cnt = 0, sx = 0, sy = 0, sz = 0;
                        bool wrap_hit = false;
                        for (int dz = -1; dz <= 1; ++dz)
                            for (int dy = -1; dy <= 1; ++dy)
                                for (int dx = -1; dx <= 1; ++dx) {
                                    if (!in_lattice(L.dim, qs[li], dx, dy, dz)) continue;
                                    const std::int64_t xx = static_cast<std::int64_t>(x) + dx, yy = static_cast<std::int64_t>(y) + dy, zz = static_cast<std::int64_t>(z) + dz;
                                    const std::size_t m = static_cast<std::size_t>((xx + nx) % nx) + static_cast<std::size_t>(nx) * (static_cast<std::size_t>((yy + ny) % ny) + static_cast<std::size_t>(ny) * static_cast<std::size_t>((zz + nz) % nz));
                                    if (!wall_like(m)) continue;
                                    ++cnt;
                                    sx += dx;
                                    sy += dy;
                                    sz += dz;
                                    if (xx < 0 || xx >= nx || yy < 0 || yy >= ny || zz < 0 || zz >= nz) wrap_hit = true;
                                }
                        e.cnt[n] = static_cast<float>(cnt);
                        e.sx[n] = static_cast<float>(sx);
                        e.sy[n] = static_cast<float>(sy);
                        e.sz[n] = static_cast<float>(sz);
                        with_wall_neighbour += cnt > 0 ? 1u : 0u;
                        const bool face = x == 0 || x == nx - 1 || y == 0 || y == ny - 1 || (L.dim == 3 && (z == 0 || z == nz - 1));
                        face_cells += face ? 1u : 0u;
                        wrapped += wrap_hit ? 1u : 0u;
                    }
            CHECK(with_wall_neighbour > 0);
            CHECK(face_cells > 0);
            CHECK(wrapped > 0);

            const struct { const char* name; const std::vector<float>* want; } fields[] = {
                {"m17b_cnt_f", &e.cnt}, {"m17b_sx_f", &e.sx}, {"m17b_sy_f", &e.sy}, {"m17b_sz_f", &e.sz}};
            for (const auto& f : fields) {
                const std::vector<float> got = floats_of_bytes(r.drv.read_field(f.name));
                REQUIRE(got.size() == n_cells);
                std::size_t bad = 0, first = n_cells;
                for (std::size_t n = 0; n < n_cells; ++n)
                    if (bits_of(got[n]) != bits_of((*f.want)[n])) {
                        if (bad++ == 0) first = n;
                    }
                CAPTURE(f.name);
                CHECK_MESSAGE(bad == 0, bad << " of " << n_cells << " cells differ; first at cell " << first << ": device " << (first < n_cells ? got[first] : 0.0f)
                                            << ", host " << (first < n_cells ? (*f.want)[first] : 0.0f));
            }
        }
    }
}
