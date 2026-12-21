#include <doctest/doctest.h>

#include <cmath>

#include "backend/probe.hpp"
#include "l1_device.hpp"

TEST_CASE("contraction probe") {
    turbolbm::backend::fresh_cache_dir("probe");
    const turbolbm::backend::ContractionProbe p = turbolbm::backend::probe_contraction(turbolbm::backend::test_device());
    const float a = 1.0f + 0x1p-12f, b = 1.0f + 0x1p-12f, c = -(1.0f + 0x1p-11f);
    volatile float product = a * b;
    const float unfused = product + c;
    CHECK(unfused == 0.0f);
    CHECK(std::fma(a, b, c) == 0x1p-24f);

    CHECK(p.unfused_ok);
    CHECK(p.fma_ok);
}
