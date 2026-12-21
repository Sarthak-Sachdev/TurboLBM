#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "base/error.hpp"
#include "base/exact_sum.hpp"

namespace turbolbm_m09b {
class ExactSum {
public:
    explicit ExactSum(double bound = 1.0) : s_(turbolbm::exact_scale(bound)) {}
    void add(double x) {
        const std::optional<std::int64_t> v = turbolbm::to_fixed(x, s_);
        if (!v) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "ARCH-33: contribution " + std::to_string(x) + " is not finite or exceeds 2^62 after scaling");
        acc_.add(*v);
    }
    int s() const { return s_; }
    std::int64_t hi() const { return acc_.hi(); }
    std::uint64_t lo() const { return acc_.lo(); }
    double value() const { return acc_.to_double(s_); }
    double minus(const ExactSum& other) const {
        turbolbm::Fixed128 d = acc_;
        d += -other.acc_;
        return d.to_double(s_);
    }

private:
    int s_;
    turbolbm::Fixed128 acc_;
};
}

using turbolbm_m09b::ExactSum;

TEST_CASE("exact sum: scale s = 62 - ceil(log2 bound)") {
    CHECK(ExactSum(1.0).s() == 62);
    CHECK(ExactSum(0.25).s() == 64);
    CHECK(ExactSum(8.0).s() == 59);
    CHECK(ExactSum(3.0).s() == 60);
    CHECK(ExactSum(1e-6).s() == 81);
}

TEST_CASE("exact sum: empty, and two contributions with a carry out of the low limb") {
    ExactSum a;
    CHECK(a.hi() == 0);
    CHECK(a.lo() == 0);
    CHECK(a.value() == 0.0);

    ExactSum b;
    b.add(0.5);
    b.add(-0.25);
    CHECK(b.hi() == 0);
    CHECK(b.lo() == (std::uint64_t{1} << 60));
    CHECK(b.value() == 0.25);
}

TEST_CASE("exact sum: the second limb takes the overflow of the first and the sign") {
    ExactSum p;
    p.add(1.0);
    p.add(1.0);
    CHECK(p.hi() == 0);
    CHECK(p.lo() == (std::uint64_t{1} << 63));
    p.add(1.0);
    p.add(1.0);
    CHECK(p.hi() == 1);
    CHECK(p.lo() == 0);
    CHECK(p.value() == 4.0);

    ExactSum n;
    n.add(-1.0);
    CHECK(n.hi() == -1);
    CHECK(n.lo() == 0xC000000000000000ull);
    CHECK(n.value() == -1.0);
    n.add(-1.0);
    n.add(-1.0);
    n.add(-1.0);
    CHECK(n.hi() == -1);
    CHECK(n.lo() == 0);
    CHECK(n.value() == -4.0);
}

TEST_CASE("exact sum: round to nearest even on the scaling") {
    const auto one = [](double x) {
        ExactSum s;
        s.add(x);
        return s;
    };
    CHECK(one(std::ldexp(1.0, -63)).lo() == 0);
    CHECK(one(std::ldexp(3.0, -63)).lo() == 2);
    CHECK(one(std::ldexp(5.0, -63)).lo() == 2);
    CHECK(one(std::ldexp(7.0, -63)).lo() == 4);
    CHECK(one(std::ldexp(1.0, -64)).lo() == 0);
    const ExactSum neg = one(-std::ldexp(5.0, -63));
    CHECK(neg.hi() == -1);
    CHECK(neg.lo() == ~std::uint64_t{0} - 1u);
    CHECK(one(std::ldexp(1.0, -62)).lo() == 1);
}

TEST_CASE("exact sum: no rounding error, order independent, differences exact") {
    ExactSum s;
    s.add(1.0);
    s.add(std::ldexp(1.0, -60));
    s.add(-1.0);
    CHECK(s.hi() == 0);
    CHECK(s.lo() == 4);
    CHECK(s.value() == std::ldexp(1.0, -60));

    ExactSum t;
    t.add(-1.0);
    t.add(1.0);
    t.add(std::ldexp(1.0, -60));
    CHECK(t.hi() == s.hi());
    CHECK(t.lo() == s.lo());

    ExactSum a, b;
    for (int i = 0; i < 4; ++i) {
        a.add(1.0);
        b.add(1.0);
    }
    a.add(std::ldexp(1.0, -62));
    CHECK(a.minus(b) == std::ldexp(1.0, -62));
    CHECK(b.minus(a) == -std::ldexp(1.0, -62));

    ExactSum c, d;
    c.add(0.75);
    d.add(0.5);
    CHECK(c.minus(d) == 0.25);
    CHECK(d.minus(c) == -0.25);
}

TEST_CASE("exact sum: a contribution above the bound or not finite is an error") {
    ExactSum s;
    CHECK_NOTHROW(s.add(1.0));
    CHECK_NOTHROW(s.add(-1.0));
    CHECK_THROWS_AS(s.add(1.0000001), turbolbm::Error);
    CHECK_THROWS_AS(s.add(-1.5), turbolbm::Error);
    CHECK_THROWS_AS(s.add(std::numeric_limits<double>::quiet_NaN()), turbolbm::Error);
    CHECK_THROWS_AS(s.add(std::numeric_limits<double>::infinity()), turbolbm::Error);

    ExactSum small(0.25);
    CHECK_NOTHROW(small.add(0.25));
    CHECK(small.lo() == (std::uint64_t{1} << 62));
    CHECK(small.value() == 0.25);
    CHECK_THROWS_AS(small.add(0.3), turbolbm::Error);
}
