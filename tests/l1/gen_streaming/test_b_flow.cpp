#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "gen_streaming/streaming_rig.hpp"

using namespace turbolbm_test_7b;

namespace {

std::vector<std::uint32_t> words_for(const StreamingRig& r, const OracleCase& oc, bool with_tag) {
    std::vector<std::uint32_t> w(kOracleCells);
    for (std::size_t n = 0; n < w.size(); ++n) w[n] = word_of(r, oc.kind[n] != 0, with_tag && oc.wall_adjacent[n] != 0);
    return w;
}

std::string ts(unsigned t) { return std::to_string(t); }

}

TEST_CASE("tag pass: the tag bit equals the oracle, other bits unchanged, a second run changes nothing") {
    for (const std::string& name : case_names()) {
        const auto oc = load_case(name);
        for (const Storage& s : storage_variants()) {
            INFO("case " << name << ", storage " << s.label);
            StreamingRig& rig = oracle_rig(oc->mode, s);
            for (const bool start_tagged : {true, false}) {
                INFO("tag set before the pass: " << start_tagged);
                std::vector<std::uint32_t> in(kOracleCells), expected(kOracleCells);
                for (std::size_t n = 0; n < in.size(); ++n) {
                    in[n] = word_of(rig, oc->kind[n] != 0, start_tagged, "u2");
                    expected[n] = word_of(rig, oc->kind[n] != 0, oc->wall_adjacent[n] != 0, "u2");
                }
                rig.upload_celltype(in);
                rig.run_tag();
                const std::vector<std::uint32_t> once = rig.download_celltype();
                CHECK(differing(once, expected) == 0);
                rig.run_tag();
                CHECK(differing(rig.download_celltype(), once) == 0);
            }
            std::size_t tagged = 0;
            for (const std::uint8_t t : oc->wall_adjacent) tagged += t;
            CHECK((tagged > 0) == oc->walls);
        }
    }
}

TEST_CASE("tag permutation: three fused steps from raw_init and from raw_fill equal the oracle, f32 and 16-bit tags") {
    for (const std::string& name : case_names()) {
        const auto oc = load_case(name);
        for (const Storage& s : storage_variants()) {
            INFO("case " << name << ", storage " << s.label);
            StreamingRig& rig = oracle_rig(oc->mode, s);
            for (const char* start : {"raw_init", "raw_fill"}) {
                INFO("start " << start);
                rig.upload_celltype(words_for(rig, *oc, true));
                rig.upload_pop(raw_array(s, oc->f(start)));
                for (unsigned t = 0; t < 3; ++t) {
                    rig.run_step(t % 2);
                    const std::vector<std::uint32_t> expected = raw_array(s, oc->f(std::string(start) + "_t" + ts(t + 1)));
                    CHECK_MESSAGE(differing(rig.download_pop(), expected) == 0, "after step " << t << " (parity " << t % 2 << ")");
                }
            }
        }
    }
}

TEST_CASE("views: load_in equals incoming_t0..t3 and load_out equals outgoing_t1..t3 along the flow") {
    for (const std::string& name : case_names()) {
        const auto oc = load_case(name);
        for (const Storage& s : storage_variants()) {
            INFO("case " << name << ", storage " << s.label);
            StreamingRig& rig = oracle_rig(oc->mode, s);
            rig.upload_celltype(words_for(rig, *oc, true));
            rig.upload_pop(raw_array(s, oc->f("raw_init")));
            for (unsigned t = 0; t <= 3; ++t) {
                INFO("time " << t);
                CHECK(differing(rig.gather_in(t % 2), decoded_array(s, oc->f("incoming_t" + ts(t)))) == 0);
                if (t >= 1) CHECK(differing(rig.gather_out(t % 2), decoded_array(s, oc->f("outgoing_t" + ts(t)))) == 0);
                if (t < 3) rig.run_step(t % 2);
            }
        }
    }
}

TEST_CASE("store_out: with the tags cleared, store_out of the loaded values equals the fused step") {
    for (const std::string& name : case_names()) {
        const auto oc = load_case(name);
        for (const Storage& s : storage_variants()) {
            INFO("case " << name << ", storage " << s.label);
            StreamingRig& rig = oracle_rig(oc->mode, s);
            rig.upload_celltype(words_for(rig, *oc, false));
            rig.upload_pop(raw_array(s, oc->f("raw_init")));
            rig.run_store_out(0);
            CHECK(differing(rig.download_pop(), raw_array(s, oc->f("raw_init_t1"))) == 0);
        }
    }
}

TEST_CASE("negative control: one_step with walls and the tags cleared gives raw_init_t1_notag, 320 elements away from raw_init_t1") {
    const auto oc = load_case("periodic_walls_one_step");
    REQUIRE(oc->has("raw_init_t1_notag"));
    for (const Storage& s : storage_variants()) {
        INFO("storage " << s.label);
        StreamingRig& rig = oracle_rig(oc->mode, s);
        rig.upload_celltype(words_for(rig, *oc, false));
        rig.upload_pop(raw_array(s, oc->f("raw_init")));
        rig.run_step(0);
        const std::vector<std::uint32_t> got = rig.download_pop();
        CHECK(differing(got, raw_array(s, oc->f("raw_init_t1_notag"))) == 0);
        CHECK(differing(got, raw_array(s, oc->f("raw_init_t1"))) == 320);

        rig.upload_celltype(words_for(rig, *oc, true));
        rig.upload_pop(raw_array(s, oc->f("raw_init")));
        rig.run_step(0);
        CHECK(differing(rig.download_pop(), raw_array(s, oc->f("raw_init_t1"))) == 0);
    }
}

TEST_CASE("store_out parity 1: from raw_init_t1 with the tags cleared equals the host store_out") {
    for (const std::string& name : case_names()) {
        const auto oc = load_case(name);
        const HostFlow flow(oracle_block(), oc->mode, oc->kind);
        for (const Storage& s : storage_variants()) {
            INFO("case " << name << ", storage " << s.label);
            StreamingRig& rig = oracle_rig(oc->mode, s);
            rig.upload_celltype(words_for(rig, *oc, false));
            std::vector<std::uint32_t> A = raw_array(s, oc->f("raw_init_t1"));
            rig.upload_pop(A);
            rig.run_store_out(1);
            flow.store_out(A, 1);
            CHECK(differing(rig.download_pop(), A) == 0);
        }
    }
}

TEST_CASE("rig guard region: an out-of-range store one element past the population buffer is reported") {
    RigConfig cfg;
    cfg.storage = storage_variants().front();
    cfg.extra_kernels =
        "KERNEL void z_oob(GLOBAL pop_f_t* restrict pop_f) {\n"
        "    if (get_global_id(0) != 0) return;\n"
        "    pop_f_st(pop_f, (ulong)19 * N_PAD, 1.0f);\n"
        "}\n";
    cfg.extra_signatures = {{"z_oob", {{"pop_f", turbolbm::ArgType::buffer}}}};
    StreamingRig& rig = rig_for("oob", cfg);
    CHECK(rig.guard_violation().empty());
    rig.run_step(0);
    be::Kernel& k = rig.program().kernel("z_oob");
    k.set("pop_f", rig.pop_buffer());
    rig.launch(k, 1, false);
    const std::string v = rig.guard_violation();
    CHECK(v.rfind("pop_f at tail offset 0 ", 0) == 0);
}
