#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace turbolbm::sim::geo {

using Vec3 = std::array<double, 3>;

class Shape;
using ShapePtr = std::shared_ptr<const Shape>;

struct Frame {
    std::array<std::uint32_t, 3> dims{};
    std::array<double, 3> origin{0.0, 0.0, 0.0}, step{1.0, 1.0, 1.0};
    std::optional<double> si_m;
};

class Shape {
public:
    virtual ~Shape() = default;
    virtual double sd(const Vec3& p) const = 0;
    virtual bool inside(const Vec3& p, double tol) const { return sd(p) <= tol; }
    virtual ShapePtr framed(const Frame&) const { return nullptr; }
    virtual std::optional<std::vector<std::uint8_t>> raster(const Frame&, unsigned, std::vector<std::string>*) const { return std::nullopt; }
};

ShapePtr for_grid(const ShapePtr& s, const Frame& f);

ShapePtr sphere(Vec3 c, double r);
ShapePtr box(Vec3 lo, Vec3 hi);
ShapePtr cylinder(Vec3 c, double r, int axis, std::optional<double> length);
ShapePtr cone(Vec3 base, int axis, double r, double h);
ShapePtr torus(Vec3 c, int axis, double R, double r);
ShapePtr half_space(Vec3 point, Vec3 normal);
ShapePtr unite(ShapePtr, ShapePtr);
ShapePtr intersect(ShapePtr, ShapePtr);
ShapePtr subtract(ShapePtr a, ShapePtr b);

std::vector<std::uint8_t> rasterise(const Shape&, std::array<std::uint32_t, 3> shape, std::optional<double> si_m = {}, unsigned threads = 0);

std::vector<std::uint8_t> rasterise_mapped(const Shape&, std::array<std::uint32_t, 3> shape,
                                           std::array<double, 3> origin, std::array<double, 3> step,
                                           std::optional<double> si_m = {}, unsigned threads = 0, std::vector<std::string>* notes = nullptr);

}
