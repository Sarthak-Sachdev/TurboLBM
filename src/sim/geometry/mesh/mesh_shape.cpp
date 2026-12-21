#include "sim/geometry/mesh/mesh_shape.hpp"

#include <cmath>
#include <memory>
#include <mutex>
#include <utility>

#include "base/error.hpp"
#include "sim/geometry/mesh/voxelise.hpp"

namespace turbolbm::sim::mesh {

namespace {

const char* const kAxis[3] = {"x", "y", "z"};

class GridMesh final : public geo::Shape {
public:
    GridMesh(std::shared_ptr<const Mesh> mesh, bool repair, std::string name, const geo::Frame& f) : repair_(repair), name_(std::move(name)), f_(f) {
        local_.triangles = mesh->triangles;
        local_.vertices = mesh->vertices;
        for (auto& p : local_.vertices) p = cell(p);
    }
    double sd(const geo::Vec3& p) const override { return inside(p, 0.0) ? -1.0 : 1.0; }
    bool inside(const geo::Vec3& p, double) const override {
        std::call_once(once_, [&] { test_ = std::make_unique<PointTest>(local_, f_.dims, repair_); });
        geo::Vec3 q = cell(p);
        if (f_.si_m)
            for (double& x : q)
                if (std::abs(x - std::nearbyint(x)) < 1e-9) x = std::nearbyint(x);
        return test_->inside(q);
    }
    std::optional<std::vector<std::uint8_t>> raster(const geo::Frame&, unsigned threads, std::vector<std::string>* notes) const override {
        VoxelOptions o;
        o.repair = repair_;
        o.threads = threads;
        VoxelReport rep;
        std::vector<std::uint8_t> mask = voxelise(local_, f_.dims, o, &rep);
        if (rep.odd_columns > 0 && notes) {
            const char* u = kAxis[(rep.axis + 1) % 3];
            const char* v = kAxis[(rep.axis + 2) % 3];
            notes->push_back("IO-5: mesh '" + name_ + "' is not watertight: " + std::to_string(rep.odd_columns) + " column(s) along " + kAxis[rep.axis] +
                             " have an odd number of crossings, the first at (" + u + ", " + v + ") = (" + std::to_string((*rep.first_odd)[0]) + ", " +
                             std::to_string((*rep.first_odd)[1]) + ")" +
                             (repair_ ? "; resolved by the majority vote of the two other axes (repair)" : "; repair=True resolves them by the majority vote of the two other axes"));
        }
        return mask;
    }

private:
    geo::Vec3 cell(const geo::Vec3& p) const {
        geo::Vec3 q;
        for (std::size_t a = 0; a < 3; ++a) q[a] = ((f_.si_m ? p[a] / *f_.si_m : p[a]) - f_.origin[a]) / f_.step[a];
        return q;
    }
    Mesh local_;
    bool repair_;
    std::string name_;
    geo::Frame f_;
    mutable std::once_flag once_;
    mutable std::unique_ptr<PointTest> test_;
};

class MeshShape final : public geo::Shape {
public:
    MeshShape(Mesh mesh, bool repair, std::string name) : mesh_(std::make_shared<const Mesh>(std::move(mesh))), repair_(repair), name_(std::move(name)) {}
    double sd(const geo::Vec3&) const override { throw Error(ErrorKind::Internal, "IO-4: a mesh is tested in the cells of a grid (Shape::framed)"); }
    geo::ShapePtr framed(const geo::Frame& f) const override { return std::make_shared<GridMesh>(mesh_, repair_, name_, f); }

private:
    std::shared_ptr<const Mesh> mesh_;
    bool repair_;
    std::string name_;
};

}

geo::ShapePtr shape(Mesh mesh, bool repair, std::string name) { return std::make_shared<MeshShape>(std::move(mesh), repair, std::move(name)); }

}
