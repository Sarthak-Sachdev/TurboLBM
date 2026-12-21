#include <doctest/doctest.h>

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "gen_streaming/streaming_rig.hpp"

using namespace turbolbm_test_7b;

TEST_CASE("split block: ghost walls, random owned walls, tag kernel and three steps equal the host flow mirror") {
    md::BlockGeometry g;
    g.owned = {6, 5, 4};
    g.split = {true, false, false};
    g.halo = 1;
    const std::uint64_t N = g.cells_padded();
    REQUIRE(N == 160);

    std::mt19937 gen(20261117);
    std::vector<std::uint8_t> kind(N, 0);
    for (std::uint64_t n = 0; n < N; ++n) {
        const auto c = g.coords(n);
        if (c[0] == 0 || c[0] == g.owned[0] + 1) {
            kind[n] = 1;
        } else {
            kind[n] = static_cast<double>(gen()) / 4294967296.0 < 0.2 ? 1 : 0;
        }
    }

    for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
        const std::string mname = mode == md::WallMode::one_step ? "one_step" : "implicit";
        INFO("mode " << mname);
        RigConfig cfg;
        cfg.block = g;
        cfg.wall = mode;
        cfg.storage = storage_variants().front();
        REQUIRE(cfg.storage.elem == md::Elem::f32);
        StreamingRig& rig = rig_for("split|" + mname, cfg);
        const HostFlow flow(g, mode, kind);

        std::vector<std::uint32_t> words(N);
        for (std::uint64_t n = 0; n < N; ++n) words[n] = word_of(rig, kind[n] != 0, false);
        rig.upload_celltype(words);
        rig.run_tag();
        const std::vector<std::uint32_t> tagged = rig.download_celltype();
        std::size_t tags = 0;
        for (std::uint64_t n = 0; n < N; ++n) {
            const bool expect = flow.tag()[n] != 0;
            tags += expect;
            CHECK_MESSAGE(tagged[n] == word_of(rig, kind[n] != 0, expect), "cell " << n);
        }
        CHECK(tags > 0);

        std::vector<float> A(kQ * N);
        for (std::size_t i = 0; i < A.size(); ++i) A[i] = static_cast<float>(1 + i);
        std::vector<std::uint32_t> raw(A.size());
        for (std::size_t i = 0; i < A.size(); ++i) raw[i] = bits_of(A[i]);
        rig.upload_pop(raw);
        for (unsigned t = 0; t < 3; ++t) {
            rig.run_step(t % 2);
            flow.step(A, t % 2, true);
            std::vector<std::uint32_t> expected(A.size());
            for (std::size_t i = 0; i < A.size(); ++i) expected[i] = bits_of(A[i]);
            CHECK_MESSAGE(differing(rig.download_pop(), expected) == 0, "after step " << t);
        }
    }
}

TEST_CASE("sparse walls: a wall plane leaves tagged and untagged updated cells, tag kernel and three steps equal the host flow mirror") {
    md::BlockGeometry g;
    g.owned = {8, 6, 4};
    g.split = {false, false, false};
    g.halo = 0;
    const std::uint64_t N = g.cells_padded();
    std::vector<std::uint8_t> kind(N, 0);
    for (std::uint64_t n = 0; n < N; ++n) kind[n] = g.coords(n)[2] == 0 ? 1 : 0;

    for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
        const std::string mname = mode == md::WallMode::one_step ? "one_step" : "implicit";
        INFO("mode " << mname);
        RigConfig cfg;
        cfg.block = g;
        cfg.wall = mode;
        cfg.storage = storage_variants().front();
        StreamingRig& rig = rig_for("sparse|" + mname, cfg);
        const HostFlow flow(g, mode, kind);

        std::size_t tagged = 0, untagged = 0;
        for (std::uint64_t n = 0; n < N; ++n) {
            if (kind[n] != 0) continue;
            (flow.tag()[n] != 0 ? tagged : untagged) += 1;
        }
        CHECK(tagged > 0);
        CHECK(untagged > 0);

        std::vector<std::uint32_t> words(N);
        for (std::uint64_t n = 0; n < N; ++n) words[n] = word_of(rig, kind[n] != 0, false);
        rig.upload_celltype(words);
        rig.run_tag();
        const std::vector<std::uint32_t> after = rig.download_celltype();
        for (std::uint64_t n = 0; n < N; ++n) CHECK_MESSAGE(after[n] == word_of(rig, kind[n] != 0, flow.tag()[n] != 0), "cell " << n);

        std::vector<float> A(kQ * N);
        std::vector<std::uint32_t> raw(A.size());
        for (std::size_t i = 0; i < A.size(); ++i) {
            A[i] = static_cast<float>(1 + i);
            raw[i] = bits_of(A[i]);
        }
        rig.upload_pop(raw);
        for (unsigned t = 0; t < 3; ++t) {
            rig.run_step(t % 2);
            flow.step(A, t % 2, true);
            std::vector<std::uint32_t> expected(A.size());
            for (std::size_t i = 0; i < A.size(); ++i) expected[i] = bits_of(A[i]);
            CHECK_MESSAGE(differing(rig.download_pop(), expected) == 0, "after step " << t);
        }
    }
}
