#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include "base/error.hpp"
#include "model/program/health.hpp"
#include "sim/core/driver.hpp"

TEST_CASE("ErrorKind::Numerical is a kind of its own, carried by turbolbm::Error") {
    using turbolbm::ErrorKind;
    CHECK((ErrorKind::Numerical != ErrorKind::InvalidArgument));
    CHECK((ErrorKind::Numerical != ErrorKind::Configuration));
    CHECK((ErrorKind::Numerical != ErrorKind::Device));
    CHECK((ErrorKind::Numerical != ErrorKind::Io));
    CHECK((ErrorKind::Numerical != ErrorKind::Internal));
    CHECK(static_cast<int>(ErrorKind::Numerical) == static_cast<int>(ErrorKind::Io) + 1);
    const turbolbm::Error e(ErrorKind::Numerical, "[ARCH-30] text");
    CHECK((e.kind() == ErrorKind::Numerical));
    CHECK(std::string(e.what()) == "[ARCH-30] text");
}

TEST_CASE("driver option defaults and the health report") {
    const turbolbm::sim::DriverOptions o;
    CHECK(o.health_interval == 1000u);
    CHECK(o.health_velocity == 0.57735026918962576);
    CHECK(std::abs(o.health_velocity - 1.0 / std::sqrt(3.0)) < 1e-15);
    CHECK((o.health_velocity > 0.57735 && o.health_velocity < 0.5774));
    CHECK(o.reduce_work_group == 256u);
    CHECK(turbolbm::model::kHealthComponents == 5u);
    CHECK(static_cast<float>(o.health_velocity * o.health_velocity) == 1.0f / 3.0f);

    turbolbm::sim::HealthReport r;
    CHECK(r.step == 0u);
    CHECK(r.block == 0u);
    CHECK(r.invalid == 0u);
    CHECK(r.fast == 0u);
    CHECK_FALSE(r.first_invalid.has_value());
    CHECK_FALSE(r.first_fast.has_value());
    CHECK(r.max_speed == 0.0);
    CHECK(r.ok());
    r.invalid = 1;
    CHECK_FALSE(r.ok());
    r.invalid = 0;
    r.fast = 1;
    CHECK_FALSE(r.ok());
    r.invalid = 2;
    CHECK_FALSE(r.ok());
    r.invalid = 0;
    r.fast = 0;
    r.max_speed = 10.0;
    CHECK(r.ok());
    static_assert(std::is_same_v<decltype(r.invalid), std::uint64_t>);
    static_assert(std::is_same_v<decltype(r.fast), std::uint64_t>);
    static_assert(std::is_same_v<decltype(r.step), std::uint64_t>);
}
