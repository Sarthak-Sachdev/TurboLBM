#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gen_streaming/streaming_rig.hpp"
#include "model/gen_streaming/init.hpp"

namespace turbolbm_test_7c {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
using turbolbm_test_7b::kOracleCells;
using turbolbm_test_7b::kQ;
using turbolbm_test_7b::OracleCase;
using turbolbm_test_7b::Storage;
using turbolbm_test_7b::StreamingRig;

inline std::string hex_float(float v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%a", static_cast<double>(v));
    return std::string(buf) + "f";
}

inline std::string equilibrium_table(const Storage& s, std::uint32_t cells = 120u) {
    const std::uint32_t entries = 19u * cells;
    std::string t = "CONSTANT float TURBOLBM_TEST_E[" + std::to_string(entries) + "] = {";
    for (std::uint32_t i = 0; i < entries; ++i) {
        if (i % 6u == 0u) t += "\n    ";
        t += hex_float(s.decoded(static_cast<float>(1u + i))) + (i + 1u < entries ? ", " : "");
    }
    t += "\n};\n";
    return t;
}

inline std::string equilibrium_stand_in() {
    return "static inline void f_feq_from_moments(const float rho, const float u[3], float feq[19]) {\n"
           "    for (int k = 0; k < 19; k++) feq[k] = TURBOLBM_TEST_E[(uint)rho * 19u + (uint)k];\n}\n";
}

struct InitBuffers {
    std::unique_ptr<be::Buffer> rho, u;
};

inline std::map<const StreamingRig*, InitBuffers>& init_buffers() {
    static std::map<const StreamingRig*, InitBuffers> buffers;
    return buffers;
}

inline StreamingRig& init_rig(md::WallMode mode, const Storage& s, md::InitFault fault = md::InitFault::none,
                              const md::BlockGeometry& block = turbolbm_test_7b::oracle_block()) {
    static std::map<std::string, std::unique_ptr<StreamingRig>> rigs;
    const std::string key = std::string(mode == md::WallMode::one_step ? "one_step|" : "implicit|") + s.label +
                            (fault == md::InitFault::none ? "|ok" : "|no_second_generation") + "|" + std::to_string(block.owned[0]) + "x" +
                            std::to_string(block.owned[1]) + "x" + std::to_string(block.owned[2]) + "h" + std::to_string(block.halo) + (block.split[0] ? "sx" : "");
    auto& slot = rigs[key];
    if (slot) return *slot;

    turbolbm_test_7b::RigConfig cfg;
    cfg.wall = mode;
    cfg.storage = s;
    cfg.block = block;
    {
        const turbolbm_test_7b::Ctx c(cfg.block, s.elem, mode);
        md::Emitter e;
        md::emit_init(e, c.sc, fault);
        cfg.extra_functions = e.text() + equilibrium_table(s, static_cast<std::uint32_t>(block.cells_padded())) + equilibrium_stand_in();
        md::Emitter ek;
        const md::KernelInfo ki = md::emit_init_kernel(ek, c.sc);
        cfg.extra_kernels = ek.text();
        be::KernelSignature sig;
        sig.name = ki.name;
        for (const md::KernelArg& a : ki.args) sig.args.emplace_back(a.name, a.type);
        cfg.extra_signatures.push_back(std::move(sig));
    }
    slot = std::make_unique<StreamingRig>(cfg);

    InitBuffers b;
    const std::uint64_t n = slot->cells();
    b.rho = slot->device().allocate(be::BufferDesc{n * 4u});
    b.u = slot->device().allocate(be::BufferDesc{3u * n * 4u});
    std::vector<float> rho(n);
    for (std::uint64_t m = 0; m < n; ++m) rho[m] = static_cast<float>(m);
    const std::vector<float> u(3u * n, 0.0f);
    slot->queue().write(*b.rho, 0, rho.size() * 4u, rho.data()).wait();
    slot->queue().write(*b.u, 0, u.size() * 4u, u.data()).wait();
    init_buffers()[slot.get()] = std::move(b);
    return *slot;
}

inline void run_init(StreamingRig& rig) {
    be::Kernel& k = rig.program().kernel("init_f");
    k.set("pop_f", rig.pop_buffer());
    k.set("fld_celltype", rig.celltype_buffer());
    k.set("fld_rho", *init_buffers().at(&rig).rho);
    k.set("fld_u", *init_buffers().at(&rig).u);
    rig.launch(k, rig.owned_cells());
}

}
