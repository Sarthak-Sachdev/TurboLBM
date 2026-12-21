#include "../sim_scheduler/fixture_m12a.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "sim/core/consumers.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_test_m12a;
using Seq = std::vector<std::string>;
using Ids = std::vector<std::size_t>;

namespace {

Ids due_at(sm::ConsumerTable& t, std::uint64_t time) {
    const std::span<const std::size_t> d = t.due(time);
    return Ids(d.begin(), d.end());
}

sm::Consumer consumer(const std::string& name, std::uint64_t start, std::uint64_t every) {
    sm::Consumer c;
    c.name = name;
    c.fields = {"rho"};
    c.start = start;
    c.every = every;
    return c;
}

turbolbm::ErrorKind kind_of(const std::function<void()>& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind();
    }
    FAIL("expected a turbolbm::Error, none thrown");
    return turbolbm::ErrorKind::Internal;
}

md::ModelConfig three_flavours(md::WallMode wall) {
    md::ModelConfig cfg = six_modules(wall);
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    return cfg;
}

using turbolbm::test::find_kernel;

const md::KernelArg* find_arg(const md::KernelInfo& k, const std::string& name) {
    for (const md::KernelArg& a : k.args)
        if (a.name == name) return &a;
    return nullptr;
}

}

TEST_CASE("consumer table") {
    sm::ConsumerTable t;
    const std::size_t a = t.add(consumer("a", 5, 10));
    const std::size_t b = t.add(consumer("b", 3, 0));
    CHECK(a == 0);
    CHECK(b == 1);
    CHECK(t.at(a).name == "a");
    CHECK(t.at(b).name == "b");
    CHECK(t.at(a).start == 5);
    CHECK(t.at(a).every == 10);

    SUBCASE("start and every") {
        CHECK(due_at(t, 0).empty());
        CHECK(due_at(t, 1).empty());
        CHECK(due_at(t, 2).empty());
        CHECK(due_at(t, 3) == Ids{b});
        CHECK(due_at(t, 4).empty());
        CHECK(due_at(t, 5) == Ids{a});
        CHECK(due_at(t, 6).empty());
        CHECK(due_at(t, 10).empty());
        CHECK(due_at(t, 13).empty());
        CHECK(due_at(t, 15) == Ids{a});
        CHECK(due_at(t, 25) == Ids{a});
        CHECK(due_at(t, 35) == Ids{a});
        CHECK(due_at(t, 100).empty());
    }
    SUBCASE("served: not due at that time, due again at the next one") {
        CHECK(due_at(t, 15) == Ids{a});
        t.served(a, 15);
        CHECK(due_at(t, 15).empty());
        CHECK(due_at(t, 25) == Ids{a});
        t.served(a, 25);
        CHECK(due_at(t, 25).empty());
        CHECK(due_at(t, 35) == Ids{a});
        CHECK(due_at(t, 3) == Ids{b});
        t.served(b, 3);
        CHECK(due_at(t, 3).empty());
    }
    SUBCASE("reset forgets every served time") {
        t.served(a, 15);
        t.served(b, 3);
        CHECK(due_at(t, 15).empty());
        CHECK(due_at(t, 3).empty());
        t.reset();
        CHECK(due_at(t, 15) == Ids{a});
        CHECK(due_at(t, 3) == Ids{b});
    }
    SUBCASE("a removed id is never due, ids are never reused") {
        t.remove(a);
        CHECK(due_at(t, 5).empty());
        CHECK(due_at(t, 15).empty());
        CHECK(due_at(t, 3) == Ids{b});
        const std::size_t c = t.add(consumer("c", 5, 10));
        CHECK(c == 2);
        CHECK(due_at(t, 5) == Ids{c});
        t.remove(c);
        CHECK(t.add(consumer("d", 0, 1)) == 3);
    }
    SUBCASE("several due consumers come in ascending id order") {
        const std::size_t c = t.add(consumer("c", 5, 5));
        const std::size_t d = t.add(consumer("d", 0, 1));
        CHECK(due_at(t, 5) == Ids{a, c, d});
        CHECK(due_at(t, 15) == Ids{a, c, d});
        CHECK(due_at(t, 10) == Ids{c, d});
        CHECK(due_at(t, 3) == Ids{b, d});
        t.served(c, 5);
        CHECK(due_at(t, 5) == Ids{a, d});
        t.remove(a);
        CHECK(due_at(t, 15) == Ids{c, d});
    }
    SUBCASE("an unknown id: turbolbm::Error InvalidArgument") {
        CHECK(kind_of([&] { t.remove(7); }) == turbolbm::ErrorKind::InvalidArgument);
        t.remove(a);
        CHECK(kind_of([&] { t.remove(a); }) == turbolbm::ErrorKind::InvalidArgument);
    }
    SUBCASE("every == 1 from start 0 is due at every time") {
        sm::ConsumerTable u;
        const std::size_t id = u.add(consumer("all", 0, 1));
        for (std::uint64_t time : {0u, 1u, 2u, 1000u}) CHECK(due_at(u, time) == Ids{id});
    }
}

TEST_CASE("moments-only kernel") {
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        CAPTURE(static_cast<int>(wall));
        const md::ModuleRegistry reg = load_modules();
        const md::ModelConfig cfg = three_flavours(wall);
        const md::ProgramSource ps = md::assemble(reg, cfg);

        const md::KernelInfo* k = find_kernel(ps, "fused_main_moments");
        REQUIRE(k != nullptr);
        CHECK((k->role == md::KernelRole::fused));
        CHECK((k->flavour == md::Flavour::moments_only));
        CHECK(k->instance == "main");
        const md::KernelArg* pop = find_arg(*k, "pop_f");
        REQUIRE(pop != nullptr);
        CHECK((pop->type == turbolbm::ArgType::buffer_const));
        const md::KernelArg* rho = find_arg(*k, "fld_rho");
        const md::KernelArg* u = find_arg(*k, "fld_u");
        REQUIRE(rho != nullptr);
        REQUIRE(u != nullptr);
        CHECK((rho->type == turbolbm::ArgType::buffer));
        CHECK((u->type == turbolbm::ArgType::buffer));
        CHECK(find_kernel(ps, "fused_main_lean") != nullptr);
        CHECK(find_kernel(ps, "fused_main_writing") != nullptr);

        sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg));
        sm::bind_kernels(s, ps);
        REQUIRE(s.moments.size() == 1);
        CHECK((s.moments[0].role == sm::PassRole::fused));
        CHECK((s.moments[0].flavour == md::Flavour::moments_only));
        CHECK(s.moments[0].name == "main");
        CHECK(s.moments[0].kernel == "fused_main_moments");
        CHECK(parity_text(s.moments[0]) == "f0");
        CHECK(seq(s.moments) == Seq{"fused_main_moments"});
        CHECK(class_names(s) == Seq{"lean", "writing"});
        CHECK(seq(s.step_class("lean").passes) == Seq{"fused_main_lean", "X{f/ddf}"});
        CHECK(seq(s.step_class("writing").passes) == Seq{"fused_main_writing", "X{f/ddf}"});
    }
}

TEST_CASE("halo fields of an on-demand consumer: moments and setup end with an exchange of them") {
    SUBCASE("mock graph") {
        const sm::ProgramGraph g = mock_graph({});

        const sm::Schedule with = sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}});
        CHECK(seq(with.moments) == Seq{"main", "X{rho,u}"});
        REQUIRE(with.moments.size() == 2);
        CHECK((with.moments[0].role == sm::PassRole::fused));
        CHECK((with.moments[0].flavour == md::Flavour::moments_only));
        CHECK(parity_text(with.moments[0]) == "f0");
        CHECK((with.moments[1].role == sm::PassRole::exchange));
        REQUIRE(with.moments[1].exchange.size() == 2);
        CHECK(with.moments[1].exchange[0].field == "rho");
        CHECK(with.moments[1].exchange[1].field == "u");
        CHECK(seq(with.setup) == Seq{"main", "X{rho,u}"});
        REQUIRE_FALSE(with.setup.empty());
        const sm::ScheduledPass* last_x = nullptr;
        for (const sm::ScheduledPass& p : with.setup)
            if (p.role == sm::PassRole::exchange) last_x = &p;
        REQUIRE(last_x != nullptr);
        CHECK(pass_text(*last_x) == "X{rho,u}");
        CHECK((&with.setup.back() == last_x));

        const sm::Schedule without = sm::make_schedule(g);
        CHECK(seq(without.moments) == Seq{"main"});
        for (const sm::ScheduledPass& p : without.setup)
            for (const sm::ExchangePart& e : p.exchange) {
                CHECK(e.field != "rho");
                CHECK(e.field != "u");
            }
    }
    SUBCASE("real modules, both wall modes") {
        for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
            CAPTURE(static_cast<int>(wall));
            const md::ModuleRegistry reg = load_modules();
            const md::ModelConfig cfg = three_flavours(wall);
            sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg), sm::ScheduleOptions{{"rho", "u"}});
            sm::bind_kernels(s, md::assemble(reg, cfg));
            CHECK(seq(s.moments) == Seq{"fused_main_moments", "X{rho,u}"});
            CHECK(class_names(s) == Seq{"lean", "writing", "writing+halo"});
            CHECK(seq(s.step_class("writing+halo").passes) == Seq{"fused_main_writing", "X{f/ddf,rho,u}"});
            bool before_init = false;
            for (const sm::ScheduledPass& p : s.setup) {
                if (p.kernel == "init_f") break;
                for (const sm::ExchangePart& e : p.exchange) before_init = before_init || e.field == "rho";
            }
            CHECK(before_init);
        }
    }
}
