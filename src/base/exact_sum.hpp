#pragma once

#include <cstdint>
#include <optional>

namespace turbolbm {

class Fixed128 {
public:
    constexpr Fixed128() = default;
    static Fixed128 from_limbs(std::uint64_t lo, std::uint64_t hi);
    void add(std::int64_t v);
    Fixed128& operator+=(const Fixed128&);
    Fixed128 operator-() const;
    friend bool operator==(const Fixed128&, const Fixed128&) = default;
    std::uint64_t lo() const;
    std::int64_t hi() const;
    double to_double(int s) const;

private:
    std::uint64_t lo_ = 0, hi_ = 0;
};

int exact_scale(double bound);

std::optional<std::int64_t> to_fixed(double v, int s);

}
