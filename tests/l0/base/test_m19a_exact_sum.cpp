#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "base/exact_sum.hpp"

using turbolbm::Fixed128;

namespace {

constexpr std::uint64_t kAll = ~std::uint64_t{0};

template <class F>
bool throws_arch33(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind() == turbolbm::ErrorKind::InvalidArgument && std::string(e.what()).rfind("ARCH-33", 0) == 0;
    }
    return false;
}

Fixed128 pow2(int k) {
    return k < 64 ? Fixed128::from_limbs(std::uint64_t{1} << k, 0) : Fixed128::from_limbs(0, std::uint64_t{1} << (k - 64));
}

std::pair<std::uint64_t, std::uint64_t> reference_limbs(const std::vector<std::int64_t>& v) {
    std::uint64_t s0 = 0, s1 = 0, negative = 0;
    for (const std::int64_t x : v) {
        const std::uint64_t u = static_cast<std::uint64_t>(x);
        s0 += u & 0xFFFFFFFFull;
        s1 += u >> 32;
        negative += x < 0 ? 1u : 0u;
    }
    const std::uint64_t shifted = s1 << 32;
    const std::uint64_t lo = s0 + shifted;
    const std::uint64_t carry = (lo < s0 ? 1u : 0u);
    const std::uint64_t hi = (s1 >> 32) + carry - negative;
    return {lo, hi};
}

}

TEST_CASE("scale from bound") {
    CHECK(turbolbm::exact_scale(1.0) == 62);
    CHECK(turbolbm::exact_scale(0.25) == 64);
    CHECK(turbolbm::exact_scale(3.0) == 60);
    CHECK(turbolbm::exact_scale(4.0) == 60);
    CHECK(turbolbm::exact_scale(1e-6) == 81);
    CHECK(turbolbm::exact_scale(std::ldexp(1.0, -80)) == 142);
    CHECK(turbolbm::exact_scale(std::ldexp(1.0, 40)) == 22);
    CHECK(turbolbm::exact_scale(std::nextafter(std::ldexp(1.0, 40), std::numeric_limits<double>::infinity())) == 21);
    CHECK(turbolbm::exact_scale(208.0) == 54);
    CHECK(turbolbm::exact_scale(2056.0) == 50);
    CHECK(turbolbm::exact_scale(std::nextafter(1.0, 0.0)) == 62);
    CHECK(turbolbm::exact_scale(std::nextafter(1.0, 2.0)) == 61);
    CHECK(turbolbm::exact_scale(0.5) == 63);
    CHECK(turbolbm::exact_scale(std::ldexp(1.0, 100)) == -38);

    CHECK(turbolbm::exact_scale(std::ldexp(1.0, 190)) == -128);
    CHECK(turbolbm::exact_scale(std::ldexp(1.0, -194)) == 256);
    CHECK(turbolbm::exact_scale(std::nextafter(std::ldexp(1.0, -194), 1.0)) == 255);
    CHECK(throws_arch33([] { (void)turbolbm::exact_scale(std::nextafter(std::ldexp(1.0, 190), std::numeric_limits<double>::infinity())); }));
    CHECK(throws_arch33([] { (void)turbolbm::exact_scale(std::ldexp(1.0, 191)); }));
    CHECK(throws_arch33([] { (void)turbolbm::exact_scale(std::ldexp(1.0, -195)); }));
    CHECK(throws_arch33([] { (void)turbolbm::exact_scale(5e-324); }));
    CHECK(throws_arch33([] { (void)turbolbm::exact_scale(std::numeric_limits<double>::max()); }));

    CHECK(throws_arch33([] { (void)turbolbm::exact_scale(0.0); }));
    CHECK(throws_arch33([] { (void)turbolbm::exact_scale(-1.0); }));
    CHECK(throws_arch33([] { (void)turbolbm::exact_scale(std::numeric_limits<double>::quiet_NaN()); }));
    CHECK(throws_arch33([] { (void)turbolbm::exact_scale(std::numeric_limits<double>::infinity()); }));
    CHECK(throws_arch33([] { (void)turbolbm::exact_scale(-std::numeric_limits<double>::infinity()); }));
}

TEST_CASE("conversion and flag") {
    using O = std::optional<std::int64_t>;
    CHECK(turbolbm::to_fixed(std::ldexp(1.0, -63), 62) == O(0));
    CHECK(turbolbm::to_fixed(std::ldexp(3.0, -63), 62) == O(2));
    CHECK(turbolbm::to_fixed(std::ldexp(5.0, -63), 62) == O(2));
    CHECK(turbolbm::to_fixed(std::ldexp(7.0, -63), 62) == O(4));
    CHECK(turbolbm::to_fixed(std::ldexp(1.0, -64), 62) == O(0));
    CHECK(turbolbm::to_fixed(-std::ldexp(5.0, -63), 62) == O(-2));
    CHECK(turbolbm::to_fixed(std::ldexp(1.0, -62), 62) == O(1));
    CHECK(turbolbm::to_fixed(0.5, 0) == O(0));
    CHECK(turbolbm::to_fixed(1.5, 0) == O(2));
    CHECK(turbolbm::to_fixed(2.5, 0) == O(2));
    CHECK(turbolbm::to_fixed(-0.5, 0) == O(0));
    CHECK(turbolbm::to_fixed(-1.5, 0) == O(-2));
    CHECK(turbolbm::to_fixed(-2.5, 0) == O(-2));
    CHECK(turbolbm::to_fixed(2.6, 0) == O(3));
    CHECK(turbolbm::to_fixed(-2.6, 0) == O(-3));

    CHECK(turbolbm::to_fixed(1.0, 62) == O(std::int64_t{1} << 62));
    CHECK(turbolbm::to_fixed(-1.0, 62) == O(-(std::int64_t{1} << 62)));
    CHECK(turbolbm::to_fixed(static_cast<double>(std::nextafter(1.0f, 2.0f)), 62) == std::nullopt);
    CHECK(turbolbm::to_fixed(static_cast<double>(std::nextafter(-1.0f, -2.0f)), 62) == std::nullopt);
    CHECK(turbolbm::to_fixed(std::nextafter(1.0, 2.0), 62) == std::nullopt);
    CHECK(turbolbm::to_fixed(2.0, 62) == std::nullopt);
    CHECK(turbolbm::to_fixed(std::numeric_limits<double>::quiet_NaN(), 62) == std::nullopt);
    CHECK(turbolbm::to_fixed(std::numeric_limits<double>::infinity(), 62) == std::nullopt);
    CHECK(turbolbm::to_fixed(-std::numeric_limits<double>::infinity(), 62) == std::nullopt);
    CHECK(turbolbm::to_fixed(0.0, 62) == O(0));
    CHECK(turbolbm::to_fixed(-0.0, 62) == O(0));
    CHECK(turbolbm::to_fixed(std::ldexp(1.0, 62), 0) == O(std::int64_t{1} << 62));
    CHECK(turbolbm::to_fixed(std::ldexp(1.0, 63), 0) == std::nullopt);

    CHECK(turbolbm::to_fixed(1e12, -10) == O(976562500));
    CHECK(turbolbm::to_fixed(std::ldexp(1.0, -100), 100) == O(1));
    CHECK(turbolbm::to_fixed(std::ldexp(1.0, 72), -10) == O(std::int64_t{1} << 62));
    CHECK(turbolbm::to_fixed(std::ldexp(1.0, 73), -10) == std::nullopt);

    CHECK_NOTHROW((void)turbolbm::to_fixed(0.0, 256));
    CHECK_NOTHROW((void)turbolbm::to_fixed(0.0, -128));
    CHECK(turbolbm::to_fixed(1.0, -128) == O(0));
    CHECK(throws_arch33([] { (void)turbolbm::to_fixed(1.0, 257); }));
    CHECK(throws_arch33([] { (void)turbolbm::to_fixed(0.0, 257); }));
    CHECK(throws_arch33([] { (void)turbolbm::to_fixed(1.0, -129); }));
}

TEST_CASE("128-bit accumulation") {
    CHECK(Fixed128() == Fixed128::from_limbs(0, 0));
    CHECK(Fixed128().lo() == 0);
    CHECK(Fixed128().hi() == 0);
    CHECK(Fixed128().to_double(62) == 0.0);

    {
        Fixed128 b;
        b.add(std::int64_t{1} << 61);
        b.add(-(std::int64_t{1} << 60));
        CHECK(b.hi() == 0);
        CHECK(b.lo() == (std::uint64_t{1} << 60));
        CHECK(b.to_double(62) == 0.25);
    }
    {
        Fixed128 p;
        p.add(std::int64_t{1} << 62);
        p.add(std::int64_t{1} << 62);
        CHECK(p.hi() == 0);
        CHECK(p.lo() == (std::uint64_t{1} << 63));
        p.add(std::int64_t{1} << 62);
        p.add(std::int64_t{1} << 62);
        CHECK(p.hi() == 1);
        CHECK(p.lo() == 0);
        CHECK(p.to_double(62) == 4.0);
    }
    {
        Fixed128 n;
        n.add(-(std::int64_t{1} << 62));
        CHECK(n.hi() == -1);
        CHECK(n.lo() == 0xC000000000000000ull);
        CHECK(n.to_double(62) == -1.0);
        n.add(-(std::int64_t{1} << 62));
        n.add(-(std::int64_t{1} << 62));
        n.add(-(std::int64_t{1} << 62));
        CHECK(n.hi() == -1);
        CHECK(n.lo() == 0);
        CHECK(n.to_double(62) == -4.0);
    }
    {
        Fixed128 n;
        n.add(-2);
        CHECK(n.hi() == -1);
        CHECK(n.lo() == kAll - 1u);
        n.add(2);
        CHECK(n == Fixed128());
    }
    {
        Fixed128 s, t;
        s.add(std::int64_t{1} << 62);
        s.add(4);
        s.add(-(std::int64_t{1} << 62));
        CHECK(s.hi() == 0);
        CHECK(s.lo() == 4);
        CHECK(s.to_double(62) == std::ldexp(1.0, -60));
        t.add(-(std::int64_t{1} << 62));
        t.add(std::int64_t{1} << 62);
        t.add(4);
        CHECK(t == s);
    }
    {
        Fixed128 a, b;
        for (int i = 0; i < 4; ++i) {
            a.add(std::int64_t{1} << 62);
            b.add(std::int64_t{1} << 62);
        }
        a.add(1);
        Fixed128 d = a;
        d += -b;
        CHECK(d.hi() == 0);
        CHECK(d.lo() == 1);
        CHECK(d.to_double(62) == std::ldexp(1.0, -62));
        Fixed128 e = b;
        e += -a;
        CHECK(e.to_double(62) == -std::ldexp(1.0, -62));
        CHECK(e == -d);
    }
    {
        Fixed128 m = Fixed128::from_limbs(kAll, 0x7FFFFFFFFFFFFFFFull);
        m.add(1);
        CHECK(m.lo() == 0);
        CHECK(m.hi() == std::numeric_limits<std::int64_t>::min());
        m.add(-1);
        CHECK(m == Fixed128::from_limbs(kAll, 0x7FFFFFFFFFFFFFFFull));
        Fixed128 z = Fixed128::from_limbs(kAll, kAll);
        z.add(1);
        CHECK(z == Fixed128());
    }
    {
        const Fixed128 xs[] = {Fixed128(), Fixed128::from_limbs(1, 0), Fixed128::from_limbs(kAll, 0), Fixed128::from_limbs(0, 1), Fixed128::from_limbs(kAll, kAll),
                               Fixed128::from_limbs(0, std::uint64_t{1} << 63), Fixed128::from_limbs(0x0123456789ABCDEFull, 0xFEDCBA9876543210ull),
                               Fixed128::from_limbs(kAll, 0x7FFFFFFFFFFFFFFFull)};
        for (const Fixed128& x : xs) {
            INFO("lo " << x.lo() << ", hi " << x.hi());
            CHECK(-(-x) == x);
            Fixed128 sum = x;
            sum += -x;
            CHECK(sum == Fixed128());
        }
        CHECK(-Fixed128::from_limbs(1, 0) == Fixed128::from_limbs(kAll, kAll));
        CHECK(-Fixed128::from_limbs(0, 1) == Fixed128::from_limbs(0, kAll));
        CHECK(-Fixed128::from_limbs(kAll, 0) == Fixed128::from_limbs(1, kAll));
    }

    std::mt19937 g(20261118);
    std::vector<std::int64_t> v(10000);
    for (std::int64_t& x : v) {
        const std::uint64_t r = static_cast<std::uint64_t>(g()) << 32 | g();
        const std::int64_t mag = static_cast<std::int64_t>(r % ((std::uint64_t{1} << 62) + 1));
        x = (g() & 1u) ? -mag : mag;
    }
    v[17] = std::int64_t{1} << 62;
    v[4000] = -(std::int64_t{1} << 62);
    const auto sum_of = [](const std::vector<std::int64_t>& w) {
        Fixed128 s;
        for (const std::int64_t x : w) s.add(x);
        return s;
    };
    const Fixed128 natural = sum_of(v);
    std::vector<std::int64_t> reversed(v.rbegin(), v.rend());
    CHECK(sum_of(reversed) == natural);
    std::vector<std::int64_t> shuffled = v;
    std::shuffle(shuffled.begin(), shuffled.end(), g);
    CHECK(sum_of(shuffled) == natural);
    Fixed128 tree;
    std::vector<Fixed128> partial;
    for (std::size_t b = 0; b < v.size(); b += 64) {
        Fixed128 p;
        for (std::size_t i = b; i < std::min(v.size(), b + 64); ++i) p.add(v[i]);
        partial.push_back(p);
    }
    for (auto it = partial.rbegin(); it != partial.rend(); ++it) tree += *it;
    CHECK(tree == natural);
    const auto ref = reference_limbs(v);
    CHECK(natural.lo() == ref.first);
    CHECK(static_cast<std::uint64_t>(natural.hi()) == ref.second);
}

TEST_CASE("correctly rounded conversion") {
    const auto with = [](int k, std::int64_t d) {
        Fixed128 x = pow2(k);
        x.add(d);
        return x;
    };
    const double p54 = std::ldexp(1.0, 54);
    CHECK(with(54, 1).to_double(0) == p54);
    CHECK(with(54, 2).to_double(0) == p54);
    CHECK(with(54, 3).to_double(0) == p54 + 4.0);
    CHECK(with(54, 6).to_double(0) == p54 + 8.0);
    CHECK(with(54, 10).to_double(0) == p54 + 8.0);
    CHECK(with(54, 14).to_double(0) == p54 + 16.0);
    CHECK((-with(54, 1)).to_double(0) == -p54);
    CHECK((-with(54, 2)).to_double(0) == -p54);
    CHECK((-with(54, 3)).to_double(0) == -(p54 + 4.0));
    CHECK((-with(54, 6)).to_double(0) == -(p54 + 8.0));
    const double p53 = std::ldexp(1.0, 53);
    CHECK(with(53, 1).to_double(0) == p53);
    CHECK(with(53, 3).to_double(0) == p53 + 4.0);
    CHECK(with(53, 2).to_double(0) == p53 + 2.0);
    CHECK(with(55, -1).to_double(0) == std::ldexp(1.0, 55));
    CHECK(with(55, -3).to_double(0) == std::ldexp(1.0, 55) - 4.0);
    CHECK(Fixed128::from_limbs(kAll, 0x7FFFFFFFFFFFFFFFull).to_double(0) == std::ldexp(1.0, 127));
    CHECK(Fixed128::from_limbs(0, std::uint64_t{1} << 63).to_double(0) == -std::ldexp(1.0, 127));
    CHECK(Fixed128::from_limbs(1, 0x8000000000000000ull).to_double(0) == -std::ldexp(1.0, 127));
    {
        Fixed128 x = Fixed128::from_limbs(std::uint64_t{1} << 12, 3);
        CHECK(x.to_double(64) == 3.0);
        x.add(1);
        CHECK(x.to_double(64) == 3.0 + std::ldexp(1.0, -51));
        CHECK((-x).to_double(64) == -(3.0 + std::ldexp(1.0, -51)));
    }
    std::mt19937 g(20261118);
    for (int i = 0; i < 2000; ++i) {
        const std::uint64_t m = (std::uint64_t{1} << 52) | ((static_cast<std::uint64_t>(g()) << 32 | g()) & ((std::uint64_t{1} << 52) - 1));
        const int t = static_cast<int>(g() % 71u);
        const int s = static_cast<int>(g() % 200u) - 20;
        Fixed128 x;
        if (t == 0) x = Fixed128::from_limbs(m, 0);
        else if (t < 64) x = Fixed128::from_limbs(m << t, m >> (64 - t));
        else x = Fixed128::from_limbs(0, m << (t - 64));
        const double expect = std::ldexp(static_cast<double>(m), t - s);
        INFO("m " << m << " t " << t << " s " << s);
        CHECK(x.to_double(s) == expect);
        CHECK((-x).to_double(s) == -expect);
    }

    {
        const Fixed128 big = Fixed128::from_limbs(0x0948eccaf8877acfull, 258);
        CHECK(throws_arch33([&] { (void)big.to_double(1098); }));
        CHECK(throws_arch33([&] { (void)big.to_double(257); }));
        CHECK(throws_arch33([&] { (void)big.to_double(-129); }));
        CHECK_NOTHROW((void)big.to_double(256));
        CHECK_NOTHROW((void)big.to_double(-128));
        CHECK(big.to_double(256) == std::ldexp(static_cast<double>(4759929015918226012879.0), -256));
        Fixed128 one;
        one.add(1);
        CHECK(throws_arch33([&] { (void)one.to_double(257); }));
        CHECK(throws_arch33([&] { (void)one.to_double(-129); }));
        CHECK(one.to_double(-128) == std::ldexp(1.0, 128));
        CHECK(one.to_double(256) == std::ldexp(1.0, -256));
    }

    Fixed128 three;
    three.add(3);
    CHECK(three.to_double(1) == 1.5);
    Fixed128 minus_one;
    minus_one.add(-1);
    CHECK(minus_one.to_double(200) == -std::ldexp(1.0, -200));
    const double zero = Fixed128().to_double(7);
    CHECK(zero == 0.0);
    CHECK_FALSE(std::signbit(zero));
    CHECK_FALSE(std::signbit((-Fixed128()).to_double(7)));
}
