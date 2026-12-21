#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "backend/cache.hpp"
#include "base/error.hpp"
#include "model/gen_storage/selftest.hpp"
#include "sim_core/m111a_rig.hpp"

using namespace turbolbm_m111a;
namespace om = turbolbm::model;

namespace {

std::string join(const std::vector<std::string>& v, const std::string& sep) {
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? sep : std::string()) + v[i];
    return s;
}

std::string f16s_part(const om::F16sSelfTest& st, om::F16sVariant requested) {
    if (st.variant == om::F16sVariant::hardware) return "f16s hardware (vectors and round trip passed)";
    if (requested == om::F16sVariant::software) return "f16s software (requested; vectors and round trip passed)";
    if (!st.hardware_tried) return "f16s software (no half-float support)";
    return "f16s software (hardware failed: " + join(st.hardware_failures, ", ") + ")";
}

const std::string kF16cPart = "f16c integer accessor (vectors and round trip passed)";

std::size_t bin_files(const std::filesystem::path& dir) {
    std::size_t n = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().extension() == ".bin") ++n;
    return n;
}

}

TEST_CASE("start-up self-test through build_model") {
    be::Device& dev = be::test_device();
    const md::ModelConfig f32_cfg = flow_config(1.6);
    const md::ModelConfig f16s_hw_cfg = flow_config(1.6, false, 0.1, md::Elem::f16s, md::F16sVariant::hardware);
    const md::ModelConfig f16s_sw_cfg = flow_config(1.6, false, 0.1, md::Elem::f16s, md::F16sVariant::software);
    const md::ModelConfig f16c_cfg = flow_config(1.6, false, 0.1, md::Elem::f16c);

    {
        const be::TransferStats before = dev.transfer_stats();
        sm::BuiltModel m = sm::build_model(dev, registry(), f32_cfg);
        const be::TransferStats after = dev.transfer_stats();
        CHECK(after.to_device_bytes == before.to_device_bytes);
        CHECK(after.to_host_bytes == before.to_host_bytes);
        CHECK(after.copies_bytes == before.copies_bytes);
        CHECK_FALSE(m.storage.f16s_used);
        CHECK_FALSE(m.storage.f16c_used);
        CHECK(m.storage.line().empty());
        sm::Driver drv(dev, m, turbolbm_m12b::computed_schedule(registry(), m));
        CHECK(drv.describe().find("storage self-test") == std::string::npos);
        const be::TransferStats b2 = dev.transfer_stats();
        sm::BuiltModel faulted = sm::build_model(dev, registry(), f32_cfg, sm::StorageFaults{om::F16sFault::store_truncate, om::F16cFault::encode_ties_even});
        const be::TransferStats a2 = dev.transfer_stats();
        CHECK(a2.to_device_bytes == b2.to_device_bytes);
        CHECK(faulted.storage.line().empty());
    }

    const om::F16sSelfTest ref = om::select_f16s_variant(dev);
    MESSAGE("f16s on '" << dev.info().name << "': hardware tried " << ref.hardware_tried << ", variant " << (ref.variant == om::F16sVariant::hardware ? "hardware" : "software"));
    {
        sm::BuiltModel m = sm::build_model(dev, registry(), f16s_hw_cfg);
        CHECK(m.config.f16s == ref.variant);
        CHECK(m.storage.f16s_used);
        CHECK_FALSE(m.storage.f16c_used);
        CHECK(m.storage.requested == om::F16sVariant::hardware);
        CHECK(m.storage.f16s.variant == ref.variant);
        CHECK(m.storage.f16s.hardware_tried == ref.hardware_tried);
        CHECK(m.storage.f16s.hardware_failures == ref.hardware_failures);
        const std::string expected = "storage self-test: " + f16s_part(ref, om::F16sVariant::hardware);
        CHECK(m.storage.line() == expected);
        sm::Driver drv(dev, m, turbolbm_m12b::computed_schedule(registry(), m));
        const std::string text = drv.describe();
        REQUIRE(text.size() > expected.size());
        CHECK(text.compare(text.size() - expected.size() - 1, expected.size() + 1, expected + "\n") == 0);
        CHECK(text.find("f16s accessor " + std::string(ref.variant == om::F16sVariant::hardware ? "hardware" : "software")) != std::string::npos);
    }
    {
        const be::TransferStats before = dev.transfer_stats();
        sm::BuiltModel again = sm::build_model(dev, registry(), f16s_hw_cfg);
        const be::TransferStats after = dev.transfer_stats();
        CHECK(after.to_device_bytes == before.to_device_bytes);
        CHECK(after.to_host_bytes == before.to_host_bytes);
        CHECK(again.config.f16s == ref.variant);
        CHECK(again.storage.line() == "storage self-test: " + f16s_part(ref, om::F16sVariant::hardware));
    }

    if (!dev.info().half_storage || ref.variant != om::F16sVariant::hardware) {
        MESSAGE("(iii) SKIPPED on '" << dev.info().name << "': the hardware f16s accessor is absent or does not pass the self-test");
    } else {
        const om::F16sSelfTest faulty = om::select_f16s_variant(dev, om::F16sFault::store_truncate);
        REQUIRE(faulty.variant == om::F16sVariant::software);
        REQUIRE_FALSE(faulty.hardware_failures.empty());
        const sm::StorageFaults faults{om::F16sFault::store_truncate, om::F16cFault::none};
        const std::string expected = "storage self-test: f16s software (hardware failed: " + join(faulty.hardware_failures, ", ") + ")";

        const be::TransferStats b1 = dev.transfer_stats();
        sm::BuiltModel m = sm::build_model(dev, registry(), f16s_hw_cfg, faults);
        const be::TransferStats a1 = dev.transfer_stats();
        CHECK(a1.to_device_bytes > b1.to_device_bytes);
        CHECK(m.config.f16s == om::F16sVariant::software);
        CHECK(m.storage.requested == om::F16sVariant::hardware);
        CHECK(m.storage.f16s.variant == om::F16sVariant::software);
        CHECK(m.storage.f16s.hardware_tried);
        CHECK(m.storage.f16s.hardware_failures == faulty.hardware_failures);
        CHECK(m.storage.line() == expected);
        {
            const be::TransferStats b2 = dev.transfer_stats();
            sm::BuiltModel again = sm::build_model(dev, registry(), f16s_hw_cfg, faults);
            CHECK(dev.transfer_stats().to_device_bytes > b2.to_device_bytes);
            CHECK(again.storage.line() == expected);
        }
        {
            sm::BuiltModel clean = sm::build_model(dev, registry(), f16s_hw_cfg);
            CHECK(clean.config.f16s == om::F16sVariant::hardware);
        }

        Rig fallback(f16s_hw_cfg, {}, smooth_state(), faults);
        Rig software(f16s_sw_cfg, {}, smooth_state());
        CHECK(software.built.config.f16s == om::F16sVariant::software);
        CHECK(software.built.storage.requested == om::F16sVariant::software);
        CHECK(software.built.storage.line() == "storage self-test: f16s software (requested; vectors and round trip passed)");
        fallback.drv->setup();
        software.drv->setup();
        fallback.drv->run(20, "lean");
        software.drv->run(20, "lean");
        const sm::RawState a = fallback.drv->raw_state(), b = software.drv->raw_state();
        REQUIRE(a.fields.size() == b.fields.size());
        bool nonzero = false;
        for (std::size_t i = 0; i < a.fields.size(); ++i) {
            CHECK(a.fields[i].first == b.fields[i].first);
            CHECK((a.fields[i].second == b.fields[i].second));
            nonzero = nonzero || std::any_of(a.fields[i].second.begin(), a.fields[i].second.end(), [](std::byte x) { return x != std::byte{0}; });
        }
        CHECK(nonzero);
    }

    {
        sm::BuiltModel m = sm::build_model(dev, registry(), f16c_cfg);
        CHECK(m.storage.f16c_used);
        CHECK_FALSE(m.storage.f16s_used);
        CHECK(m.storage.line() == "storage self-test: " + kF16cPart);
        const be::TransferStats before = dev.transfer_stats();
        sm::BuiltModel again = sm::build_model(dev, registry(), f16c_cfg);
        CHECK(dev.transfer_stats().to_device_bytes == before.to_device_bytes);
        CHECK(again.storage.line() == "storage self-test: " + kF16cPart);
        sm::Driver drv(dev, m, turbolbm_m12b::computed_schedule(registry(), m));
        const std::string text = drv.describe();
        const std::string line = "storage self-test: " + kF16cPart + "\n";
        REQUIRE(text.size() > line.size());
        CHECK(text.compare(text.size() - line.size(), line.size(), line) == 0);
    }
    for (const om::F16cFault fault : {om::F16cFault::encode_ties_even, om::F16cFault::decode_flush_subnormal}) {
        INFO("f16c fault " << (fault == om::F16cFault::encode_ties_even ? "encode_ties_even" : "decode_flush_subnormal"));
        be::fresh_cache_dir("m111a_f16c_reference");
        REQUIRE_FALSE(om::f16c_self_test_failures(dev, fault).empty());
        const std::size_t self_test_programs = bin_files(be::cache_dir());
        be::fresh_cache_dir("m111a_f16c_build");
        const Thrown t = catch_error([&] { (void)sm::build_model(dev, registry(), f16c_cfg, sm::StorageFaults{om::F16sFault::none, fault}); });
        CHECK(t.thrown);
        CHECK(t.kind == turbolbm::ErrorKind::Device);
        CHECK(t.what.rfind("f16c self-test fails on device '" + dev.info().name + "' (driver " + dev.info().driver + "):", 0) == 0);
        CHECK(bin_files(be::cache_dir()) == self_test_programs);
        CHECK(self_test_programs > 0);
    }
}
