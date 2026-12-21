#include "base/exact_sum.hpp"

#include <bit>
#include <cmath>
#include <string>

#include "base/error.hpp"

namespace turbolbm {

namespace {

constexpr std::uint64_t kAll = ~std::uint64_t{0};

bool low_bits_set(std::uint64_t lo, std::uint64_t hi, int n) {
    if (n <= 0) return false;
    if (n <= 64) return (lo & (n == 64 ? kAll : (std::uint64_t{1} << n) - 1u)) != 0;
    return lo != 0 || (hi & (n == 128 ? kAll : (std::uint64_t{1} << (n - 64)) - 1u)) != 0;
}

bool bit_at(std::uint64_t lo, std::uint64_t hi, int i) { return i < 64 ? ((lo >> i) & 1u) != 0 : ((hi >> (i - 64)) & 1u) != 0; }

}

Fixed128 Fixed128::from_limbs(std::uint64_t lo, std::uint64_t hi) {
    Fixed128 r;
    r.lo_ = lo;
    r.hi_ = hi;
    return r;
}

void Fixed128::add(std::int64_t v) {
    const std::uint64_t u = static_cast<std::uint64_t>(v);
    const std::uint64_t l = lo_ + u;
    hi_ = hi_ + (v < 0 ? kAll : 0u) + (l < u ? 1u : 0u);
    lo_ = l;
}

Fixed128& Fixed128::operator+=(const Fixed128& o) {
    const std::uint64_t l = lo_ + o.lo_;
    hi_ = hi_ + o.hi_ + (l < o.lo_ ? 1u : 0u);
    lo_ = l;
    return *this;
}

Fixed128 Fixed128::operator-() const {
    const std::uint64_t l = ~lo_ + 1u;
    return from_limbs(l, ~hi_ + (l == 0 ? 1u : 0u));
}

std::uint64_t Fixed128::lo() const { return lo_; }

std::int64_t Fixed128::hi() const { return static_cast<std::int64_t>(hi_); }

double Fixed128::to_double(int s) const {
    if (s < -128 || s > 256) throw Error(ErrorKind::InvalidArgument, "ARCH-33: scale " + std::to_string(s) + " is outside [-128, 256]");
    if (lo_ == 0 && hi_ == 0) return 0.0;
    const bool negative = (hi_ >> 63) != 0;
    const Fixed128 mag = negative ? -*this : *this;
    const std::uint64_t mlo = mag.lo_, mhi = mag.hi_;
    const int b = mhi != 0 ? 64 + std::bit_width(mhi) : std::bit_width(mlo);
    const double sign = negative ? -1.0 : 1.0;
    if (b <= 53) return std::ldexp(sign * static_cast<double>(mlo), -s);
    int sh = b - 53;
    std::uint64_t m = sh >= 64 ? mhi >> (sh - 64) : (mlo >> sh) | (mhi << (64 - sh));
    const bool round_bit = bit_at(mlo, mhi, sh - 1);
    const bool sticky = low_bits_set(mlo, mhi, sh - 1);
    if (round_bit && (sticky || (m & 1u) != 0)) ++m;
    if (m == (std::uint64_t{1} << 53)) {
        m >>= 1;
        ++sh;
    }
    return std::ldexp(sign * static_cast<double>(m), sh - s);
}

int exact_scale(double bound) {
    if (!std::isfinite(bound) || !(bound > 0.0)) throw Error(ErrorKind::InvalidArgument, "ARCH-33: the bound of an exact sum must be finite and positive");
    int e = 0;
    const double f = std::frexp(bound, &e);
    const int s = 62 - (f == 0.5 ? e - 1 : e);
    if (s < -128 || s > 256) throw Error(ErrorKind::InvalidArgument, "ARCH-33: the bound " + std::to_string(bound) + " needs scale " + std::to_string(s) + ", outside [-128, 256]");
    return s;
}

std::optional<std::int64_t> to_fixed(double v, int s) {
    if (s < -128 || s > 256) throw Error(ErrorKind::InvalidArgument, "ARCH-33: scale " + std::to_string(s) + " is outside [-128, 256]");
    if (!std::isfinite(v)) return std::nullopt;
    const double x = std::ldexp(v, s);
    if (!(std::fabs(x) <= 0x1.0p62)) return std::nullopt;
    return static_cast<std::int64_t>(std::nearbyint(x));
}

}
