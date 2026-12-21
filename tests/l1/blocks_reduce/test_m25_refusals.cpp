#include <ostream>

#include <doctest/doctest.h>

#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "blocks_reduce/m25_rig.hpp"

using namespace turbolbm_m25;

namespace {

namespace m13 = turbolbm_m13b;

template <class F>
bool refused(F&& f, const std::string& prefix) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        INFO("message: " << e.what());
        return e.kind() == turbolbm::ErrorKind::InvalidArgument && std::string(e.what()).rfind(prefix, 0) == 0;
    }
    return false;
}

md::ModelConfig small_cfg() {
    m13::Row row{m13::LatSpec{"d2q9", {18, 16, 1}}, m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
    md::ModelConfig cfg = f19::force_config(row, "streaming.inplace");
    cfg.modules.push_back("observe.sums");
    cfg.params["omega"] = md::ParamValue{{1.0 / 0.7}, false};
    cfg.params["body_force"] = md::ParamValue{{1e-5, -4e-6, 0.0}, false};
    return cfg;
}

dm::PartitionSpec small_partition() {
    dm::PartitionSpec p;
    p.global = {18, 16, 1};
    p.cuts = {std::vector<std::uint32_t>{7}, std::vector<std::uint32_t>{6}, {}};
    p.periodic = {true, true, true};
    p.halo = 1;
    p.devices = 1;
    return p;
}

}

TEST_CASE("refusals of the reductions on a block group, which stays usable") {
    Rig r(small_cfg(), small_partition());
    const std::size_t N = 18 * 16;
    std::vector<std::uint32_t> codes(N, 0u);
    const turbolbm::model::BitGroup* kind = r.single->built.registry.celltypes.find("kind");
    REQUIRE(kind != nullptr);
    std::vector<std::uint64_t> cells;
    std::vector<std::uint32_t> ids;
    for (std::size_t n = 0; n < N; ++n)
        if ((n % 18) >= 8 && (n % 18) <= 10 && (n / 18) >= 5 && (n / 18) <= 7) {
            codes[n] = kind->code("wall");
            cells.push_back(n);
            ids.push_back(1u);
        }
    std::vector<std::byte> payload(ids.size() * sizeof(std::uint32_t));
    std::memcpy(payload.data(), ids.data(), payload.size());

    SUBCASE("before setup") {
        CHECK(refused([&] { (void)r.group->sum_incoming("f"); }, "ARCH-33"));
        CHECK(refused([&] { (void)r.group->forces("f", std::vector<sm::ForceBody>{sm::ForceBody{1, 0, std::nullopt}}); }, "CORE-23"));
    }
    SUBCASE("set_sparse_list") {
        CHECK(refused([&] { r.group->set_sparse_list("rho", cells, payload); }, "ARCH-47"));
        CHECK(refused([&] { r.group->set_sparse_list("nonexistent", cells, payload); }, "ARCH-47"));
        std::vector<std::uint64_t> unsorted = cells;
        std::swap(unsorted[0], unsorted[1]);
        CHECK(refused([&] { r.group->set_sparse_list("body_id", unsorted, payload); }, "ARCH-47"));
        std::vector<std::uint64_t> dup = cells;
        dup[1] = dup[0];
        CHECK(refused([&] { r.group->set_sparse_list("body_id", dup, payload); }, "ARCH-47"));
        std::vector<std::uint64_t> outside = cells;
        outside.back() = N;
        CHECK(refused([&] { r.group->set_sparse_list("body_id", outside, payload); }, "ARCH-47"));
        std::vector<std::byte> shortp = payload;
        shortp.pop_back();
        CHECK(refused([&] { r.group->set_sparse_list("body_id", cells, shortp); }, "ARCH-47"));
    }
    SUBCASE("after setup") {
        r.write("celltype", words_from_codes(r.single->built.registry, codes));
        r.write("rho", turbolbm_m09b::bytes_of(std::vector<float>(N, 1.0f)));
        r.write("u", turbolbm_m09b::bytes_of(std::vector<float>(2 * N, 0.0f)));
        r.group->set_sparse_list("body_id", cells, payload);
        r.single->drv.set_sparse_list("body_id", cells, payload);
        r.setup();
        const sm::IncomingSums before = r.group->sum_incoming("f");
        CHECK(refused([&] { (void)r.group->sum_incoming("f", sm::ExactScale{1.0, 40}); }, "ARCH-33"));
        CHECK(refused([&] { (void)r.group->sum_incoming("g"); }, "ARCH-33"));
        CHECK(refused([&] { (void)r.group->forces("g", std::vector<sm::ForceBody>{sm::ForceBody{1, 0, std::nullopt}}); }, "CORE-23"));
        CHECK(refused([&] { (void)r.group->forces("f", std::vector<sm::ForceBody>{sm::ForceBody{0, 0, std::nullopt}}); }, "CORE-23"));
        CHECK(refused([&] { (void)r.group->forces("f", std::vector<sm::ForceBody>{sm::ForceBody{1, 1, std::nullopt}}); }, "CORE-23"));
        CHECK(refused([&] { (void)r.group->forces("f", std::vector<sm::ForceBody>{sm::ForceBody{0, 1, std::nullopt}}); }, "CORE-24"));
        CHECK(refused([&] { (void)r.group->forces("f", std::vector<sm::ForceBody>{sm::ForceBody{7, 0, std::nullopt}}); }, "CORE-24"));
        CHECK(refused([&] { (void)r.group->forces("f", std::vector<sm::ForceBody>{sm::ForceBody{1, 0, std::array<double, 3>{5.0, 5.0, 1.0}}}); }, "CORE-24"));
        CHECK(same_sums(r.group->sum_incoming("f"), before));
        CHECK(same_sums(r.single->drv.sum_incoming("f"), before));
        const sm::ForceBody b1{1, 0, std::nullopt};
        const std::vector<sm::ForceResult> a = r.single->drv.forces("f", std::span<const sm::ForceBody>(&b1, 1));
        const std::vector<sm::ForceResult> g = r.group->forces("f", std::span<const sm::ForceBody>(&b1, 1));
        REQUIRE(a.size() == 1);
        REQUIRE(g.size() == 1);
        CHECK(same_force(a[0], g[0]));
        CHECK(a[0].links > 0);
        CHECK(r.group->forces("f", std::span<const sm::ForceBody>()).empty());
    }
}

TEST_CASE("block default torque point: a split block refuses forces and force series without R, an unsplit group allows them, the group's forces is unchanged") {
    for (const bool split : {true, false}) {
        INFO(std::string(split ? "2 x 2 blocks" : "one block"));
        dm::PartitionSpec part = small_partition();
        if (!split) part.cuts = {};
        Rig r(small_cfg(), part);
        const std::size_t N = 18 * 16;
        std::vector<std::uint32_t> codes(N, 0u);
        const turbolbm::model::BitGroup* kind = r.single->built.registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        std::vector<std::uint64_t> cells;
        std::vector<std::uint32_t> ids;
        for (std::size_t n = 0; n < N; ++n)
            if ((n % 18) >= 8 && (n % 18) <= 10 && (n / 18) >= 5 && (n / 18) <= 7) {
                codes[n] = kind->code("wall");
                cells.push_back(n);
                ids.push_back(1u);
            }
        std::vector<std::byte> payload(ids.size() * sizeof(std::uint32_t));
        std::memcpy(payload.data(), ids.data(), payload.size());
        r.write("celltype", words_from_codes(r.single->built.registry, codes));
        r.write("rho", turbolbm_m09b::bytes_of(std::vector<float>(N, 1.0f)));
        r.write("u", turbolbm_m09b::bytes_of(std::vector<float>(2 * N, 0.0f)));
        r.group->set_sparse_list("body_id", cells, payload);
        r.single->drv.set_sparse_list("body_id", cells, payload);
        r.setup();
        const sm::ForceBody b1{1, 0, std::nullopt};
        const std::span<const sm::ForceBody> one(&b1, 1);
        for (std::size_t b = 0; b < r.group->size(); ++b) {
            if (split) {
                CHECK(refused([&] { (void)r.group->driver(b).forces("f", one); }, "CORE-24"));
                sm::ForceSeries fs;
                fs.set = "f";
                fs.bodies = {b1};
                CHECK(refused([&] { (void)r.group->driver(b).add_force_series(fs); }, "CORE-24"));
            } else {
                CHECK(r.group->driver(b).forces("f", one).size() == 1);
            }
        }
        const std::vector<sm::ForceResult> a = r.single->drv.forces("f", one);
        const std::vector<sm::ForceResult> g = r.group->forces("f", one);
        REQUIRE(g.size() == 1);
        CHECK(same_force(a[0], g[0]));
    }
}
