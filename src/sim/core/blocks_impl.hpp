#pragma once

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "domain/partition.hpp"
#include "domain/transport/transport.hpp"
#include "model/gen_exchange/exchange_plan.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/blocks_test.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::sim {

struct ExchangeLink {
    std::uint32_t neighbour = 0;
    std::uint64_t capacity = 0;
    std::unique_ptr<backend::Buffer> send, recv;
    std::unique_ptr<domain::HostStaged> stage;
};

struct XPair {
    std::uint32_t sender = 0, ctx = 0;
    std::unique_ptr<backend::Buffer> mirror;
    std::unique_ptr<domain::HostStaged> stage;
    std::vector<backend::Event> mreaders;
    std::vector<std::uint32_t> mreader_blocks;
};

struct XPoint {
    struct Msg {
        std::uint32_t code = 0;
        std::uint64_t base = 0;
        model::MessageLayout layout;
    };
    struct Block {
        std::unique_ptr<backend::Buffer> table;
        std::uint32_t p_lo = 0, p_hi = 0, u1_lo = 0, u1_hi = 0, u2_lo = 0, u2_hi = 0;
        std::uint64_t p_items = 0, u1_items = 0, u2_items = 0;
        std::uint64_t messages = 0, bytes = 0;
        std::vector<std::uint32_t> in_pairs;
        std::vector<std::uint32_t> in_senders;
        std::vector<std::uint32_t> readers_to;
        std::vector<Msg> msgs;
    };
    std::vector<std::string> names;
    std::vector<Block> blocks;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> range;
    std::vector<std::uint32_t> wblock;
    std::vector<char> packed;
};

struct XState {
    bool built = false;
    std::vector<backend::Device*> ctx;
    std::vector<std::uint32_t> ctx_of;
    std::vector<std::unique_ptr<backend::Buffer>> send;
    std::vector<std::uint64_t> capacity;
    std::vector<XPair> pairs;
    std::vector<std::vector<int>> pair_of;
    std::vector<std::vector<std::uint32_t>> pairs_of;
    std::vector<std::string> kinds;
    std::size_t set_kinds = 0;
    std::vector<std::string> parity_arg;
    std::map<std::pair<std::vector<std::string>, bool>, std::unique_ptr<XPoint>> points;
    std::vector<std::array<const backend::Buffer*, 2>> bound_table;
    std::vector<std::vector<backend::Event>> readers;
    std::vector<std::vector<std::uint32_t>> reader_blocks;
    bool log_on = false;
    std::vector<ExchangeOp> last_ops;
    std::vector<std::vector<ExchangeOp>> history;
    bool history_on = false;
};

std::vector<std::string> distinct_names(const std::vector<ExchangePart>& parts);
domain::Offset negate(const domain::Offset& o);
bool has_sum(const std::vector<ExchangePart>& parts);
void zero_sum_ghosts(const domain::Block& blk, std::uint32_t comps, std::uint32_t eb, std::vector<std::byte>& local);
[[noreturn]] void internal(const std::string& what);

struct GroupSeries {
    ForceSeries cfg;
    std::vector<std::size_t> ids;
    std::uint64_t pending = 0;
    std::vector<ForceResult> done;
    std::vector<int> s_torque;
};

struct BlockGroup::Impl {
    std::vector<backend::Device*> devices;
    BlockGroupConfig cfg;
    std::unique_ptr<domain::Partition> part;
    bool split = false;
    bool fs_user_types = false;
    Schedule schedule;
    std::vector<std::unique_ptr<BuiltModel>> built;
    std::vector<std::array<std::optional<ExchangeLink>, 27>> links;
    XState xs;
    std::vector<std::unique_ptr<Driver>> drivers;
    std::vector<ExchangeCounters> counters;
    std::string failure;
    std::map<std::string, std::pair<std::vector<std::uint64_t>, std::vector<std::byte>>, std::less<>> lists;

    std::map<std::size_t, GroupSeries> series;
    std::size_t next_series = 0;
    std::vector<std::byte> ct_mirror;
    bool ct_mirror_ok = false;
    std::uint64_t ct_gen = 0;
    std::map<std::string, std::size_t, std::less<>> field_index;
    std::vector<std::uint64_t> field_points;
    std::string first_set;
    std::set<std::string> host_input;
    std::set<std::string> host_dirty;
    void flush_host_writes();
    std::uint64_t empty_activations = 0;

    void usable() const;
    const model::FieldSpec& field(std::string_view name) const;
    std::uint64_t global_cells() const;
    std::vector<std::byte> beyond_word(const model::FieldSpec&) const;
    std::vector<std::byte> gather_field(const model::FieldSpec&, std::vector<std::vector<std::byte>>& locals) const;
    std::vector<float> gather_floats(std::uint32_t comps, const std::vector<std::vector<float>>& locals) const;

    void default_torque_points(std::vector<ForceBody>& bodies) const;

    void after_step();
    void drain_series(GroupSeries&);

    bool particles = false;
    bool particle_gather = false;
    lagrangian::E2Geometry e2_geometry(std::uint32_t block) const;
    void particle_exchange();
    void check_particle_health();

    void build_links();
    void run_record(std::string_view record);
    void exchange(const std::vector<ExchangePart>& parts, const std::vector<std::pair<std::string, std::uint32_t>>& parity, bool finalisation);
    void exchange_per_message(const std::vector<ExchangePart>& parts, const std::vector<std::pair<std::string, std::uint32_t>>& parity, bool finalisation);

    void build_merged();
    const XPoint& tables_for(const std::vector<std::string>& names, bool finalisation);
    bool fault_skips(const model::Section& sec, const domain::Offset& o, bool finalisation) const;
    std::vector<std::uint32_t> merged_parities(const std::vector<std::string>& names, const std::vector<std::pair<std::string, std::uint32_t>>& parity) const;
    backend::Event launch_merged(std::uint32_t b, bool pack, const XPoint::Block& pb, std::uint32_t lo, std::uint32_t hi, std::uint64_t items, const std::vector<std::uint32_t>& parities, backend::Deps deps);
    bool merged_in_place() const { return cfg.exchange_path == ExchangePath::merged; }
    void exchange_merged(const std::vector<ExchangePart>& parts, const std::vector<std::pair<std::string, std::uint32_t>>& parity, bool finalisation);
    void full_ddf_exchange();
};

struct BlockGroupTestAccess {
    static BlockGroup::Impl& impl(BlockGroup& g) { return *g.impl_; }
    static const BlockGroup::Impl& impl(const BlockGroup& g) { return *g.impl_; }
};

}
