#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/probe.hpp"
#include "l1_device.hpp"
#include "model/gen_storage/f16s_soft.hpp"
#include "model/gen_storage/gen_storage.hpp"

namespace {

constexpr unsigned NX = 6, NY = 5, NZ = 4, NP = NX * NY * NZ, Q = 19;
constexpr int C[Q][3] = {{0, 0, 0},  {1, 0, 0},  {-1, 0, 0}, {0, 1, 0},  {0, -1, 0}, {0, 0, 1},  {0, 0, -1},
                         {1, 1, 0},  {-1, -1, 0}, {1, 0, 1},  {-1, 0, -1}, {0, 1, 1},  {0, -1, -1}, {1, -1, 0},
                         {-1, 1, 0}, {1, 0, -1}, {-1, 0, 1}, {0, 1, -1}, {0, -1, 1}};

unsigned nb_index(unsigned n, unsigned k) {
    const unsigned x = n % NX, y = (n / NX) % NY, z = n / (NX * NY);
    const unsigned xn = (x + NX + C[k][0]) % NX, yn = (y + NY + C[k][1]) % NY, zn = (z + NZ + C[k][2]) % NZ;
    return xn + NX * (yn + NY * zn);
}

std::uint64_t address(const std::string& addr, unsigned n, unsigned k) {
    return static_cast<std::uint64_t>(k) * NP + (addr == "nb" ? nb_index(n, k) : n);
}

std::string kernel_source(const std::string& elem, const std::string& mode, const std::string& addr) {
    using namespace turbolbm::model;
    const Elem e = elem == "f32" ? Elem::f32 : Elem::f16s;
    const F16sVariant var = elem == "hw" ? F16sVariant::hardware : F16sVariant::software;
    const std::vector<StorageBuffer> bufs{{"pop_f", e}};
    std::string s = std::string(turbolbm::backend::portability_prologue()) + "\n" + accessor_section(bufs, var);
    s += "#define N_PAD " + std::to_string(NP) + "u\n";
    const bool is_load = mode == "load";
    if (is_load)
        s += "static inline void f_load_in(const uint n, const GLOBAL pop_f_t* restrict pop_f, float pop[19]) {\n";
    else
        s += "static inline void f_store_out(const uint n, GLOBAL pop_f_t* restrict pop_f, const float pop[19]) {\n";
    s += "  const uint x = n % 6u, y = (n / 6u) % 5u, z = n / 30u;\n";
    if (addr == "loop") {
        s += "  for (uint k = 0u; k < " + std::to_string(Q) + "u; ++k) {\n";
        if (is_load)
            s += "    pop[k] = pop_f_ld(pop_f, (ulong)k * 120ul + (ulong)n);\n";
        else
            s += "    pop_f_st(pop_f, (ulong)k * 120ul + (ulong)n, pop[k]);\n";
        s += "  }\n";
    } else {
        for (unsigned k = 0; k < Q; ++k) {
            std::string idx = "n";
            const std::string kk = std::to_string(k);
            if (addr == "nb") {
                s += "  const uint nb" + kk + " = ((x + " + std::to_string(NX + C[k][0]) + "u) % 6u) + 6u * (((y + " +
                     std::to_string(NY + C[k][1]) + "u) % 5u) + 5u * ((z + " + std::to_string(NZ + C[k][2]) + "u) % 4u));\n";
                idx = "nb" + kk;
            }
            const std::string a = "(ulong)" + idx + " + " + std::to_string(static_cast<unsigned long long>(k) * NP) + "ul";
            if (is_load)
                s += "  pop[" + kk + "] = pop_f_ld(pop_f, " + a + ");\n";
            else
                s += "  pop_f_st(pop_f, " + a + ", pop[" + kk + "]);\n";
        }
    }
    s += "  (void)x; (void)y; (void)z;\n}\n";
    s += "KERNEL void t_shape(GLOBAL pop_f_t* restrict pop_f, GLOBAL float* restrict out) {\n"
         "  const uint n = (uint)get_global_id(0);\n"
         "  if (n >= N_PAD) return;\n";
    if (is_load) {
        s += "  float pop[19];\n  for (uint k = 0u; k < 19u; ++k) pop[k] = 0.0f;\n"
             "  f_load_in(n, pop_f, pop);\n"
             "  float sum = 0.0f;\n  for (uint k = 0u; k < 19u; ++k) sum += pop[k];\n"
             "  out[n] = sum;\n";
    } else {
        s += "  const float pop[19] = {";
        for (unsigned k = 0; k < Q; ++k) s += std::to_string(k + 1) + ".0f * 0x1p-10f" + (k + 1 < Q ? ", " : "");
        s += "};\n  f_store_out(n, pop_f, pop);\n  (void)out;\n";
    }
    s += "}\n";
    return s;
}

std::size_t run_shape(turbolbm::backend::Device& dev, const std::string& elem, const std::string& mode, const std::string& addr,
                      std::uint64_t gws, std::uint32_t lws) {
    using namespace turbolbm::backend;
    const std::string src = kernel_source(elem, mode, addr);
    const std::vector<KernelSignature> sigs{{"t_shape", {{"pop_f", turbolbm::ArgType::buffer}, {"out", turbolbm::ArgType::buffer}}}};
    BuildOptions opt;
    opt.f16s_variant = elem == "hw" ? "hardware" : "software";
    auto prog = dev.build(src, sigs, opt);
    const std::size_t esize = elem == "f32" ? 4 : 2, elems = static_cast<std::size_t>(Q) * NP, bytes = elems * esize;
    std::vector<unsigned char> init(bytes, 0);
    if (mode == "load")
        for (std::size_t i = 0; i < elems; ++i) {
            if (esize == 2) {
                const std::uint16_t h = turbolbm::model::f16s_soft_encode(0x3A800000u);
                std::memcpy(&init[2 * i], &h, 2);
            } else {
                const float f = 0x1p-10f;
                std::memcpy(&init[4 * i], &f, 4);
            }
        }
    auto pop = dev.allocate(BufferDesc{bytes});
    auto out = dev.allocate(BufferDesc{NP * 4});
    auto q = dev.queue();
    q->write(*pop, 0, bytes, init.data());
    const std::vector<float> zeros(NP, 0.0f);
    q->write(*out, 0, NP * 4, zeros.data());
    Kernel& k = prog->kernel("t_shape");
    k.set("pop_f", *pop);
    k.set("out", *out);
    Launch l;
    l.global = {gws, 1, 1};
    l.local = {lws, 1, 1};
    q->launch(k, l).wait();
    std::size_t bad = 0;
    if (mode == "load") {
        std::vector<float> res(NP);
        q->read(*out, 0, NP * 4, res.data()).wait();
        for (unsigned n = 0; n < NP; ++n) bad += res[n] != (n < gws ? static_cast<float>(Q) * 0x1p-10f : 0.0f);
    } else {
        std::vector<unsigned char> res(bytes), expect(bytes, 0);
        q->read(*pop, 0, bytes, res.data()).wait();
        for (unsigned n = 0; n < NP && n < gws; ++n)
            for (unsigned kk = 0; kk < Q; ++kk) {
                const std::uint64_t a = address(addr, n, kk);
                const float v = static_cast<float>(kk + 1) * 0x1p-10f;
                if (esize == 4) {
                    std::memcpy(&expect[4 * a], &v, 4);
                } else {
                    std::uint32_t b;
                    std::memcpy(&b, &v, 4);
                    const std::uint16_t h = turbolbm::model::f16s_soft_encode(b);
                    std::memcpy(&expect[2 * a], &h, 2);
                }
            }
        for (std::size_t i = 0; i < bytes; ++i) bad += res[i] != expect[i];
    }
    q->finish();
    return bad;
}

}

TEST_CASE("f16s accessors in the 19-slot cell shape: in range and bit-identical to the host codec") {
    turbolbm::backend::Device& dev = turbolbm::backend::test_device();
    turbolbm::backend::fresh_cache_dir("f16s_cell_shape");
    const struct {
        std::uint64_t gws;
        std::uint32_t lws;
    } launches[] = {{1, 1}, {2, 1}, {2, 2}, {16, 16}, {120, 1}, {120, 8}, {120, 120}, {128, 64}};
    std::size_t runs = 0;
    for (const char* elem : {"soft", "hw", "f32"})
        for (const char* mode : {"store", "load"})
            if (std::string(elem) != "hw" || dev.info().half_storage)
                for (const char* addr : {"self", "nb", "loop"})
                    for (const auto& la : launches) {
                        CAPTURE(elem);
                        CAPTURE(mode);
                        CAPTURE(addr);
                        CAPTURE(la.gws);
                        CAPTURE(la.lws);
                        CHECK(run_shape(dev, elem, mode, addr, la.gws, la.lws) == 0u);
                        ++runs;
                    }
    MESSAGE("shapes run: " << runs);
}
