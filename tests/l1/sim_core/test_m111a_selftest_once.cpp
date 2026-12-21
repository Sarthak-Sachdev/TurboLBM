#include <ostream>

#include <doctest/doctest.h>

#include "sim_core/m111a_rig.hpp"

using namespace turbolbm_m111a;

TEST_CASE("self-test once per process" * doctest::skip()) {
    be::Device& dev = be::test_device();
    for (const md::Elem storage : {md::Elem::f16c, md::Elem::f16s}) {
        const md::ModelConfig cfg = storage == md::Elem::f16c ? flow_config(1.6, false, 0.1, md::Elem::f16c) : flow_config(1.6, false, 0.1, md::Elem::f16s, md::F16sVariant::hardware);
        INFO("storage " << (storage == md::Elem::f16c ? "f16c" : "f16s"));
        const be::TransferStats a = dev.transfer_stats();
        sm::BuiltModel first = sm::build_model(dev, registry(), cfg);
        const be::TransferStats b = dev.transfer_stats();
        CHECK(b.to_device_bytes > a.to_device_bytes);
        CHECK_FALSE(first.storage.line().empty());
        sm::BuiltModel second = sm::build_model(dev, registry(), cfg);
        const be::TransferStats c = dev.transfer_stats();
        CHECK(c.to_device_bytes == b.to_device_bytes);
        CHECK(c.to_host_bytes == b.to_host_bytes);
        CHECK(second.storage.line() == first.storage.line());
    }
}
