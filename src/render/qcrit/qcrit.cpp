#include "render/qcrit/qcrit.hpp"

#include <map>
#include <string>
#include <utility>

#include "base/error.hpp"
#include "render/core/binding.hpp"
#include "render/core/sections.hpp"
#include "render/mc/mc_section.hpp"
#include "render/slices/slices.hpp"

namespace turbolbm::render {

QBox q_box(const BlockInputs& in) {
    QBox b;
    for (std::size_t a = 0; a < 3; ++a) {
        const bool split = in.geometry.split[a];
        b.lo[a] = split ? -1 : 0;
        b.n[a] = in.geometry.owned[a] + (split ? 2u : 0u);
    }
    return b;
}

namespace {

const char* kQFunctions = R"(static inline float rd_q_u(const GLOBAL float* restrict rd_qu, const uint k, const long n)
{
    return rd_qu[(ulong)k * RD_NPAD + (ulong)n];
}
static inline int rd_q_open(const GLOBAL fld_celltype_t* restrict fld_celltype, const int gx, const int gy, const int gz, long* n)
{
    *n = rd_cell(gx, gy, gz);
    return *n >= 0 && !RD_IS_WALL(rd_ct_at(gx, gy, gz));
}
static inline float rd_q_speed(const GLOBAL float* restrict rd_qu, const long n)
{
    const float a = rd_q_u(rd_qu, 0u, n), b = rd_q_u(rd_qu, 1u, n), c = rd_q_u(rd_qu, 2u, n);
    return sqrt(a * a + b * b + c * c);
})";

const char* kQComputeBody = R"({
    const uint id = (uint)get_global_id(0);
    if (id >= RD_Q_CELLS) return;
    const int gx = (int)(id % RD_QN_X) + RD_QLO_X + RD_OFF_X;
    const int gy = (int)((id / RD_QN_X) % RD_QN_Y) + RD_QLO_Y + RD_OFF_Y;
    const int gz = (int)(id / (RD_QN_X * RD_QN_Y)) + RD_QLO_Z + RD_OFF_Z;
    const long n = rd_cell(gx, gy, gz);
    if (n < 0) return;
    if (RD_IS_WALL(rd_ct_at(gx, gy, gz))) {
        rd_q[n] = 0.0f;
        return;
    }
    float g[9];
    for (int j = 0; j < 3; ++j) {
        const int dx = j == 0 ? 1 : 0, dy = j == 1 ? 1 : 0, dz = j == 2 ? 1 : 0;
        long np, nm;
        const int op = rd_q_open(fld_celltype, gx + dx, gy + dy, gz + dz, &np);
        const int om = rd_q_open(fld_celltype, gx - dx, gy - dy, gz - dz, &nm);
        for (uint i = 0u; i < 3u; ++i) {
            const float c = rd_q_u(rd_qu, i, n);
            float d = 0.0f;
            if (op != 0 && om != 0) d = 0.5f * (rd_q_u(rd_qu, i, np) - rd_q_u(rd_qu, i, nm));
            else if (op != 0) d = rd_q_u(rd_qu, i, np) - c;
            else if (om != 0) d = c - rd_q_u(rd_qu, i, nm);
            g[3u * i + (uint)j] = d;
        }
    }
    rd_q[n] = -0.5f * (g[0] * g[0] + g[4] * g[4] + g[8] * g[8] + 2.0f * (g[1] * g[3] + g[2] * g[6] + g[5] * g[7]));
})";

const std::string kQCellHead = R"(    const int gx = (int)(id % RD_DUAL_X) + RD_OFF_X;
    const int gy = (int)((id / RD_DUAL_X) % RD_DUAL_Y) + RD_OFF_Y;
    const int gz = (int)(id / (RD_DUAL_X * RD_DUAL_Y)) + RD_OFF_Z;
    const Basis b = rd_basis(rd_settings);
    const float iso = as_float(rd_settings[)" + settings_ix(kSettingsIso, kSetQValue) + R"(]);
    float v[8];
    long nc[8];
    float sum = 0.0f, speed = 0.0f;
    int nonwall = 0;
    uint wallmask = 0u;
    for (int c = 0; c < 8; ++c) {
        const int cx = gx + (c & 1), cy = gy + ((c >> 1) & 1), cz = gz + ((c >> 2) & 1);
        const long n = rd_cell(cx, cy, cz);
        float val = 0.0f;
        nc[c] = n;
        if (n < 0 || RD_IS_WALL(rd_ct_at(cx, cy, cz))) {
            wallmask |= 1u << c;
        } else {
            val = rd_q[n];
            sum += val;
            ++nonwall;
        }
        v[c] = val;
    }
    if (wallmask != 0u) {
        const float sub = nonwall > 0 ? sum / (float)nonwall : 1.0f;
        for (int c = 0; c < 8; ++c)
            if (((wallmask >> c) & 1u) != 0u) v[c] = sub;
    }
    const uint cfg = mc_cube_index(v, iso);
    int finite = 1;
    for (int c = 0; c < 8; ++c) finite = finite && isfinite(v[c]);
    const uint cnt = finite != 0 ? rd_mc_nibble(cfg, 15) : 0u;
    if (cnt == 0u) return;
    for (int c = 0; c < 8; ++c)
        if (((wallmask >> c) & 1u) == 0u) speed += rd_q_speed(rd_qu, nc[c]);
    float c0[3];
    slice_colour(rd_settings[)" + settings_ix(kSettingsIso, kSetQMap) + R"(], slice_scale(nonwall > 0 ? speed / (float)nonwall : 0.0f, as_float(rd_settings[)" +
                              settings_ix(kSettingsIso, kSetQRangeMin) + R"(]), as_float(rd_settings[)" + settings_ix(kSettingsIso, kSetQRangeMax) + R"(])), c0);
    for (uint i = 0u; i < cnt; ++i) {
)";

}

void emit_q_section(SectionContext& c) {
    if (c.st.isosurface) throw Error(ErrorKind::Internal, "GFX-36: a frame has one isosurface scalar: the Q surface and the isosurface are never in one program");
    const model::ModelRegistry& reg = *c.in.registry;
    const model::FieldSpec* u = reg.fields.find("u");
    if (u == nullptr) throw Error(ErrorKind::Configuration, "GFX-36: the Q-criterion needs the velocity u, which the model lacks");
    const QBox box = q_box(c.in);
    static const char axis[3] = {'X', 'Y', 'Z'};
    for (std::size_t a = 0; a < 3; ++a) {
        const std::string x(1, axis[a]);
        c.e.line("#define RD_QLO_" + x + " " + std::to_string(box.lo[a]));
        c.e.line("#define RD_QN_" + x + " " + std::to_string(box.n[a]) + "u");
    }
    c.e.line("#define RD_Q_CELLS " + std::to_string(static_cast<std::uint64_t>(box.n[0]) * box.n[1] * box.n[2]) + "u");
    if (u->components != 3) throw Error(ErrorKind::Internal, "GFX-36: the Q-criterion reads three components of u (a flat grid is refused at the declaration)");
    if (c.st.slice_fields.empty()) c.e.line(slice_map_text());
    emit_mc_common(c, "");
    c.e.line(kQFunctions);

    using model::Elem;
    const model::FieldSpec& ct = *reg.fields.find("celltype");
    {
        c.begin_kernel("rd_q_copy", "", {sim_arg(*u), own_arg(kQUBuffer, Elem::f32)}, {c.in.geometry.owned[0], c.in.geometry.owned[1], c.in.geometry.owned[2]});
        c.e.line(R"({
    const ulong id = (ulong)get_global_id(0);
    if (id >= RD_OWNED_CELLS) return;
    const long x = (long)(id % RD_OWN_X), y = (long)((id / RD_OWN_X) % RD_OWN_Y), z = (long)(id / ((ulong)RD_OWN_X * RD_OWN_Y));
    const long n = (x + RD_PAD_X) + (long)RD_PADDED_X * ((y + RD_PAD_Y) + (long)RD_PADDED_Y * (z + RD_PAD_Z));
    for (uint k = 0u; k < 3u; ++k) rd_qu[(ulong)k * RD_NPAD + (ulong)n] = (float)fld_u_ld(fld_u, (ulong)k * RD_NPAD + (ulong)n);
})");
    }
    {
        c.begin_kernel("rd_q_pack", "", {own_arg(kQUBuffer, Elem::f32, true), own_arg(kQSendIdxBuffer, Elem::u32, true), own_arg(kQSendBuffer, Elem::f32)}, {0, 0, 0});
        c.e.line(R"({
    const uint i = (uint)get_global_id(0);
    if (i >= rd_qsi[0]) return;
    const ulong n = (ulong)rd_qsi[1u + i];
    for (uint k = 0u; k < 3u; ++k) rd_qs[3u * i + k] = rd_qu[(ulong)k * RD_NPAD + n];
})");
    }
    {
        c.begin_kernel("rd_q_unpack", "", {own_arg(kQUBuffer, Elem::f32), own_arg(kQRecvIdxBuffer, Elem::u32, true), own_arg(kQRecvBuffer, Elem::f32, true)}, {0, 0, 0});
        c.e.line(R"({
    const uint i = (uint)get_global_id(0);
    if (i >= rd_qri[0]) return;
    const ulong n = (ulong)rd_qri[1u + i];
    for (uint k = 0u; k < 3u; ++k) rd_qu[(ulong)k * RD_NPAD + n] = rd_qr[3u * i + k];
})");
    }
    c.begin_kernel("rd_q_compute", "", {sim_arg(ct), own_arg(kQUBuffer, Elem::f32, true), own_arg(kQBuffer, Elem::f32)}, {box.n[0], box.n[1], box.n[2]});
    c.e.line(kQComputeBody);
    c.e.line("static inline void rd_q_cell(const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL float* restrict rd_q, const GLOBAL float* restrict rd_qu, GLOBAL uint* restrict rd_frame, const GLOBAL uint* restrict rd_settings, const uint id, const uint mode)\n{");
    c.e.line(kQCellHead + mc_triangle_text() + mc_shaded_tail_text());
    const std::array<std::uint32_t, 3> d = iso_dual_dims(c.in);
    for (const int pass : {1, 2}) {
        c.begin_kernel("rd_q_" + std::to_string(pass), "", {sim_arg(ct), own_arg(kQBuffer, Elem::f32, true), own_arg(kQUBuffer, Elem::f32, true), own_arg(kFrameBuffer, Elem::u32), own_arg(kSettingsBuffer, Elem::u32, true)}, d);
        c.e.line("{\n    const uint id = (uint)get_global_id(0);\n    if (id >= RD_DUAL_CELLS) return;\n    rd_q_cell(fld_celltype, rd_q, rd_qu, rd_frame, rd_settings, id, " + std::to_string(pass) + "u);\n}");
    }
}

void BlockRenderer::q_copy_and_pack() {
    if (!st_.qcriterion) throw Error(ErrorKind::Internal, "GFX-36: the Q-criterion needs RenderSettings::qcriterion");
    const std::uint64_t npad = in_.geometry.cells_padded();
    if (!qu_) {
        qu_ = in_.device->allocate(backend::BufferDesc{12 * npad, false, false});
        q_ = in_.device->allocate(backend::BufferDesc{4 * npad, false, false});
        const std::vector<float> zeros(npad, 0.0f);
        (void)in_.queue->write(*q_, 0, 4 * npad, zeros.data());
    }
    const std::array<std::uint32_t, 3>& o = in_.geometry.owned;
    launch_1d("rd_q_copy", static_cast<std::uint64_t>(o[0]) * o[1] * o[2]);
    if (qsend_n_ > 0) launch_1d("rd_q_pack", qsend_n_);
}

void BlockRenderer::q_set_exchange(std::span<const std::uint32_t> send_cells, std::span<const std::uint32_t> recv_cells) {
    const auto list = [&](std::span<const std::uint32_t> cells, std::unique_ptr<backend::Buffer>& idx, std::unique_ptr<backend::Buffer>& data, std::uint32_t& n) {
        n = static_cast<std::uint32_t>(cells.size());
        if (n == 0) return;
        std::vector<std::uint32_t> words{n};
        words.insert(words.end(), cells.begin(), cells.end());
        idx = in_.device->allocate(backend::BufferDesc{4 * static_cast<std::uint64_t>(words.size()), false, false});
        (void)in_.queue->write(*idx, 0, 4 * static_cast<std::uint64_t>(words.size()), words.data());
        data = in_.device->allocate(backend::BufferDesc{12 * static_cast<std::uint64_t>(n), false, false});
    };
    list(send_cells, qsend_idx_, qsend_, qsend_n_);
    list(recv_cells, qrecv_idx_, qrecv_, qrecv_n_);
}

void BlockRenderer::q_unpack_and_compute() {
    if (qrecv_n_ > 0) launch_1d("rd_q_unpack", qrecv_n_);
    const QBox b = q_box(in_);
    launch_1d("rd_q_compute", static_cast<std::uint64_t>(b.n[0]) * b.n[1] * b.n[2]);
}

void BlockRenderer::raster_q(const int pass) {
    const std::string kernel = pass_kernel("rd_q", pass);
    const std::array<std::uint32_t, 3> d = iso_dual_dims(in_);
    const std::uint64_t cells = static_cast<std::uint64_t>(d[0]) * d[1] * d[2];
    if (cells == 0) return;
    launch_1d(kernel, cells);
}

std::vector<float> BlockRenderer::read_q() const {
    if (!q_) throw Error(ErrorKind::InvalidArgument, "GFX-36: no frame with the Q surface has been rendered");
    std::vector<float> q(in_.geometry.cells_padded());
    in_.queue->read(*q_, 0, 4 * static_cast<std::uint64_t>(q.size()), q.data()).wait();
    return q;
}

QExchange::QExchange(std::span<const std::unique_ptr<BlockRenderer>> blocks) {
    const std::size_t nb = blocks.size();
    std::map<std::pair<std::size_t, std::size_t>, std::vector<std::pair<std::uint32_t, std::uint32_t>>> cells;
    for (std::size_t y = 0; y < nb; ++y) {
        const BlockInputs& in = blocks[y]->inputs();
        const model::BlockGeometry& g = in.geometry;
        if (g.index64()) throw Error(ErrorKind::Configuration, "GFX-36: the Q-criterion indexes a block with 32-bit cell numbers, and block " + std::to_string(y) + " has 2^32 padded cells or more");
        const std::array<std::uint32_t, 3> pad = g.pad();
        std::array<int, 3> lo{}, hi{};
        for (std::size_t a = 0; a < 3; ++a) {
            if (g.split[a] && pad[a] < 2)
                throw Error(ErrorKind::Configuration, "GFX-36: the Q-criterion needs a padding of 2 cells on the split axis " + std::to_string(a) + " (block " + std::to_string(y) + " has " + std::to_string(pad[a]) + "; GFX-26)");
            lo[a] = g.split[a] ? -2 : 0;
            hi[a] = static_cast<int>(g.owned[a]) + (g.split[a] ? 2 : 0);
        }
        for (int z = lo[2]; z < hi[2]; ++z)
            for (int yy = lo[1]; yy < hi[1]; ++yy)
                for (int x = lo[0]; x < hi[0]; ++x) {
                    const std::array<int, 3> d{x, yy, z};
                    bool owned = true, beyond = false;
                    std::array<std::int64_t, 3> gc{};
                    for (std::size_t a = 0; a < 3; ++a) {
                        owned = owned && d[a] >= 0 && d[a] < static_cast<int>(g.owned[a]);
                        std::int64_t v = static_cast<std::int64_t>(in.offset[a]) + d[a];
                        const std::int64_t n = in.global[a];
                        if (in.periodic[a]) v = ((v % n) + n) % n;
                        else beyond = beyond || v < 0 || v >= n;
                        gc[a] = v;
                    }
                    if (owned || beyond) continue;
                    std::size_t from = nb;
                    for (std::size_t b = 0; b < nb && from == nb; ++b) {
                        const BlockInputs& o = blocks[b]->inputs();
                        bool in_b = true;
                        for (std::size_t a = 0; a < 3; ++a) in_b = in_b && gc[a] >= o.offset[a] && gc[a] < static_cast<std::int64_t>(o.offset[a]) + o.geometry.owned[a];
                        if (in_b) from = b;
                    }
                    if (from == nb) throw Error(ErrorKind::Internal, "GFX-36: no block owns a cell of the halo of the copy of u");
                    const BlockInputs& o = blocks[from]->inputs();
                    const std::uint64_t src = o.geometry.owned_index(static_cast<std::uint32_t>(gc[0] - o.offset[0]), static_cast<std::uint32_t>(gc[1] - o.offset[1]), static_cast<std::uint32_t>(gc[2] - o.offset[2]));
                    const std::uint64_t dst = g.index(static_cast<std::uint32_t>(x + static_cast<int>(pad[0])), static_cast<std::uint32_t>(yy + static_cast<int>(pad[1])), static_cast<std::uint32_t>(z + static_cast<int>(pad[2])));
                    cells[{from, y}].emplace_back(static_cast<std::uint32_t>(src), static_cast<std::uint32_t>(dst));
                }
    }
    std::vector<std::vector<std::uint32_t>> send(nb), recv(nb);
    for (std::size_t x = 0; x < nb; ++x)
        for (std::size_t y = 0; y < nb; ++y) {
            const auto it = cells.find({x, y});
            if (it == cells.end()) continue;
            Pair p{x, y, send[x].size(), 0, it->second.size()};
            for (const auto& [s, d] : it->second) send[x].push_back(s);
            pairs_.push_back(p);
        }
    for (std::size_t y = 0; y < nb; ++y)
        for (Pair& p : pairs_) {
            if (p.to != y) continue;
            p.dst = recv[y].size();
            for (const auto& [s, d] : cells[{p.from, y}]) recv[y].push_back(d);
        }
    for (std::size_t b = 0; b < nb; ++b) blocks[b]->q_set_exchange(send[b], recv[b]);
}

void QExchange::run(std::span<const std::unique_ptr<BlockRenderer>> blocks) {
    for (const std::unique_ptr<BlockRenderer>& b : blocks) {
        b->q_copy_and_pack();
        b->flush();
    }
    if (!pairs_.empty()) {
        for (const std::unique_ptr<BlockRenderer>& b : blocks) b->inputs().queue->finish();
        std::vector<float> host;
        for (const Pair& p : pairs_) {
            BlockRenderer& from = *blocks[p.from];
            BlockRenderer& to = *blocks[p.to];
            const std::uint64_t bytes = 12 * p.cells;
            if (from.inputs().device == to.inputs().device) {
                (void)to.inputs().queue->copy(*from.q_send(), 12 * p.src, *to.q_recv(), 12 * p.dst, bytes);
            } else {
                host.resize(3 * p.cells);
                from.inputs().queue->read(*from.q_send(), 12 * p.src, bytes, host.data()).wait();
                (void)to.inputs().queue->write(*to.q_recv(), 12 * p.dst, bytes, host.data());
            }
        }
    }
    for (const std::unique_ptr<BlockRenderer>& b : blocks) b->q_unpack_and_compute();
}

}
