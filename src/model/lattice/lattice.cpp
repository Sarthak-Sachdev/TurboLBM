#include "model/lattice/lattice.hpp"

#include "base/error.hpp"
#include <string>

namespace turbolbm {

namespace {

using Vec = std::array<int, 3>;

constexpr bool weights_ok(std::span<const double> w) {
    double s = 0.0;
    for (const double x : w) s += x;
    return s > 1.0 - 1e-15 && s < 1.0 + 1e-15;
}

template <std::size_t Q>
constexpr bool table_ok(const std::array<Vec, Q>& c, const std::array<int, Q>& opp, int dim) {
    static_assert(Q % 2 == 1, "MEM-2: q is odd");
    for (int a = 0; a < 3; ++a)
        if (c[0][static_cast<std::size_t>(a)] != 0) return false;
    for (std::size_t k = 0; k < Q; ++k) {
        for (int a = 0; a < 3; ++a) {
            const int v = c[k][static_cast<std::size_t>(a)];
            if (v < -1 || v > 1) return false;
            if (a >= dim && v != 0) return false;
        }
        for (std::size_t m = k + 1; m < Q; ++m)
            if (c[k] == c[m]) return false;
        const std::size_t o = k == 0 ? 0 : (k % 2 == 1 ? k + 1 : k - 1);
        if (static_cast<std::size_t>(opp[k]) != o) return false;
        for (int a = 0; a < 3; ++a)
            if (c[o][static_cast<std::size_t>(a)] != -c[k][static_cast<std::size_t>(a)]) return false;
    }
    return true;
}

constexpr std::array<Vec, 19> kC19 = {{
    {0, 0, 0},   {1, 0, 0},  {-1, 0, 0},  {0, 1, 0},   {0, -1, 0}, {0, 0, 1},   {0, 0, -1},
    {1, 1, 0},   {-1, -1, 0}, {1, 0, 1},  {-1, 0, -1}, {0, 1, 1},  {0, -1, -1}, {1, -1, 0},
    {-1, 1, 0},  {1, 0, -1}, {-1, 0, 1},  {0, 1, -1},  {0, -1, 1},
}};

constexpr std::array<double, 19> kW19 = {
    1.0 / 3.0,
    1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0, 1.0 / 18.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0,
};

constexpr std::array<int, 19> kOpp19 = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};

static_assert(table_ok(kC19, kOpp19, 3));

constexpr Lattice kD3Q19{"d3q19", 3, 19, kC19, kW19, kOpp19, 1.0 / 3.0};
static_assert(kD3Q19.q == static_cast<int>(kC19.size()) && weights_ok(kD3Q19.w));

constexpr std::array<Vec, 5> kC5 = {{{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}}};
constexpr std::array<double, 5> kW5 = {1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0};
constexpr std::array<int, 5> kOpp5 = {0, 2, 1, 4, 3};
static_assert(table_ok(kC5, kOpp5, 2));
constexpr Lattice kD2Q5{"d2q5", 2, 5, kC5, kW5, kOpp5, 1.0 / 3.0};
static_assert(kD2Q5.q == static_cast<int>(kC5.size()) && weights_ok(kD2Q5.w));

constexpr std::array<Vec, 7> kC7 = {{{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
constexpr std::array<double, 7> kW7 = {1.0 / 4.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0, 1.0 / 8.0};
constexpr std::array<int, 7> kOpp7 = {0, 2, 1, 4, 3, 6, 5};
static_assert(table_ok(kC7, kOpp7, 3));
constexpr Lattice kD3Q7{"d3q7", 3, 7, kC7, kW7, kOpp7, 1.0 / 4.0};
static_assert(kD3Q7.q == static_cast<int>(kC7.size()) && weights_ok(kD3Q7.w));

constexpr std::array<Vec, 9> kC9 = {{{0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {1, 1, 0}, {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0}}};
constexpr std::array<double, 9> kW9 = {4.0 / 9.0, 1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,
                                       1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0};
constexpr std::array<int, 9> kOpp9 = {0, 2, 1, 4, 3, 6, 5, 8, 7};
static_assert(table_ok(kC9, kOpp9, 2));
constexpr Lattice kD2Q9{"d2q9", 2, 9, kC9, kW9, kOpp9, 1.0 / 3.0};
static_assert(kD2Q9.q == static_cast<int>(kC9.size()) && weights_ok(kD2Q9.w));

constexpr std::array<Vec, 15> kC15 = {{
    {0, 0, 0},  {1, 0, 0},  {-1, 0, 0},  {0, 1, 0},  {0, -1, 0}, {0, 0, 1},  {0, 0, -1}, {1, 1, 1},
    {-1, -1, -1}, {1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {-1, 1, -1}, {-1, 1, 1}, {1, -1, -1},
}};
constexpr std::array<double, 15> kW15 = {
    2.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 9.0,  1.0 / 72.0,
    1.0 / 72.0, 1.0 / 72.0, 1.0 / 72.0, 1.0 / 72.0, 1.0 / 72.0, 1.0 / 72.0, 1.0 / 72.0,
};
constexpr std::array<int, 15> kOpp15 = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13};
static_assert(table_ok(kC15, kOpp15, 3));
constexpr Lattice kD3Q15{"d3q15", 3, 15, kC15, kW15, kOpp15, 1.0 / 3.0};
static_assert(kD3Q15.q == static_cast<int>(kC15.size()) && weights_ok(kD3Q15.w));

constexpr std::array<Vec, 27> kC27 = {{
    {0, 0, 0},   {1, 0, 0},  {-1, 0, 0},  {0, 1, 0},   {0, -1, 0}, {0, 0, 1},   {0, 0, -1},
    {1, 1, 0},   {-1, -1, 0}, {1, 0, 1},  {-1, 0, -1}, {0, 1, 1},  {0, -1, -1}, {1, -1, 0},
    {-1, 1, 0},  {1, 0, -1}, {-1, 0, 1},  {0, 1, -1},  {0, -1, 1},
    {1, 1, 1},   {-1, -1, -1}, {1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {-1, 1, -1}, {-1, 1, 1}, {1, -1, -1},
}};
constexpr std::array<double, 27> kW27 = {
    8.0 / 27.0,
    2.0 / 27.0, 2.0 / 27.0, 2.0 / 27.0, 2.0 / 27.0, 2.0 / 27.0, 2.0 / 27.0,
    1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0,
    1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0, 1.0 / 54.0,
    1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0, 1.0 / 216.0,
};
constexpr std::array<int, 27> kOpp27 = {0, 2,  1,  4,  3,  6,  5,  8,  7,  10, 9,  12, 11, 14,
                                        13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25};
static_assert(table_ok(kC27, kOpp27, 3));
constexpr Lattice kD3Q27{"d3q27", 3, 27, kC27, kW27, kOpp27, 1.0 / 3.0};
static_assert(kD3Q27.q == static_cast<int>(kC27.size()) && weights_ok(kD3Q27.w));

const Lattice* const kAll[6] = {&kD2Q5, &kD2Q9, &kD3Q7, &kD3Q15, &kD3Q19, &kD3Q27};

}

const Lattice& lattice(std::string_view name) {
    for (const Lattice* l : kAll)
        if (l->name == name) return *l;
    throw Error(ErrorKind::InvalidArgument, "unknown lattice: " + std::string(name));
}

std::span<const Lattice* const> all_lattices() { return kAll; }

LatticeKind lattice_kind(const Lattice& lat) {
    if (lat.name == "d2q9" || lat.name == "d3q15" || lat.name == "d3q19" || lat.name == "d3q27") return LatticeKind::hydrodynamic;
    if (lat.name == "d2q5" || lat.name == "d3q7") return LatticeKind::scalar;
    throw Error(ErrorKind::InvalidArgument, "unknown lattice: " + std::string(lat.name));
}

}
