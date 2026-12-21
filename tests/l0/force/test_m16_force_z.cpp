#include <ostream>

#include <doctest/doctest.h>

#include <string>

#include "../assembler/m17b_support.hpp"

using namespace turbolbm_m17b;

namespace {

md::ModelConfig with_force(const Lat& lat, const char* streaming, double fx, double fy, double fz) {
    md::ModelConfig c = config(lat, streaming, md::WallMode::one_step);
    c.params["body_force"] = md::ParamValue{{fx, fy, fz}, false};
    return c;
}

}

TEST_CASE("two-dimensional force refused at configuration: z component of body_force on D2Q9") {
    const md::ModuleRegistry reg = registry_with();
    for (const char* streaming : {"streaming.inplace", "streaming.two_array"}) {
        INFO(streaming);
        try {
            md::assemble(reg, with_force(kD2Q9, streaming, 1e-5, 0.0, 1e-7));
            FAIL("a z component of 1e-7 on D2Q9 was accepted");
        } catch (const turbolbm::Error& e) {
            CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
            const std::string w = e.what();
            CHECK(w.find("body_force") != std::string::npos);
            CHECK(w.find("force.uniform") != std::string::npos);
            CHECK(w.find("CORE-10") != std::string::npos);
            CHECK(w.find("1e-07") != std::string::npos);
        }
        CHECK_THROWS_AS(md::assemble(reg, with_force(kD2Q9, streaming, 0.0, 0.0, -1e-7)), turbolbm::Error);
        CHECK_NOTHROW(md::assemble(reg, with_force(kD2Q9, streaming, 1e-5, -2e-5, 0.0)));
        CHECK_NOTHROW(md::assemble(reg, with_force(kD3Q19, streaming, 1e-5, 0.0, 1e-7)));
        CHECK_NOTHROW(md::assemble(reg, with_force(kD3Q27, streaming, 1e-5, 0.0, 1e-7)));
    }
}

TEST_CASE("the default of body_force (zero) builds on every lattice") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD2Q9, &kD3Q19, &kD3Q27}) {
        INFO(lat->module);
        CHECK_NOTHROW(md::assemble(reg, config(*lat, "streaming.inplace", md::WallMode::one_step)));
    }
}
