#pragma once

#include <array>
#include <bitset>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <toml++/toml.hpp>

#include "model/modules/errors.hpp"

namespace turbolbm::model {

enum class Stage : uint8_t { guard = 1, load, incoming, moments, force, velocity,
                             equilibrium, observe, relaxation, collide, outgoing, store };
enum class Flavour : uint8_t { lean, writing, moments_only };
using FlavourSet = std::bitset<3>;
enum class Elem : uint8_t { f32, f16s, f16c, f64, u8, u16, u32, i32, i64, u64 };
const char* elem_name(Elem);
std::optional<Elem> elem_from(std::string_view);
enum class WallMode : uint8_t { one_step, implicit };
enum class ParamType : uint8_t { f32, i32, vec3, f32_array };

struct Access {
    enum class Kind { local, force, param, nb, celltype, celltype_out, field } kind = Kind::field;
    std::string set, name, part, text;
    SrcPos pos;
};

struct ParamDecl {
    std::string name;
    ParamType type = ParamType::f32;
    uint32_t len = 1;
    std::vector<double> def;
    std::optional<std::array<double, 2>> range;
    bool range_open = false;
    std::string doc;
    bool force = false;
    std::optional<std::array<double, 2>> warn_range;
    std::string warn_requirement;
    bool shear_rate = false;
    SrcPos pos;
};

inline const char* range_violation(const ParamDecl& p, double v) {
    if (!p.range) return nullptr;
    if (!(v >= (*p.range)[0] && v <= (*p.range)[1])) return "lies outside the range";
    if (p.range_open && (v == (*p.range)[0] || v == (*p.range)[1])) return "equals a bound of the open range";
    return nullptr;
}

struct SetReference : std::variant<double, std::string> {
    using std::variant<double, std::string>::variant;
    using std::variant<double, std::string>::operator=;
};

struct SetDecl {
    std::string name, lattice;
    Elem elem = Elem::f32;
    SetReference reference;
    SrcPos pos;
};

enum class FieldKind { scalar, vector, ddf, sparse, lagrangian };
enum class Mirror { device_only, mirrored };
enum class HaloMode { none, read, ddf, sum };
enum class HaloShape { faces, faces_edges, full };
enum class Persistence { checkpointed, derived, scratch };
enum class ClassUse { input, output, unused };

struct NeighbourRuleDecl {
    std::string cls, near, stencil;
    SrcPos pos;
    bool user = false;
};

struct FieldDecl {
    std::string name;
    Elem element = Elem::f32;
    FieldKind kind = FieldKind::scalar;
    uint32_t components = 1;
    std::string kind_arg;
    bool per_direction = false;
    Mirror mirror = Mirror::device_only;
    HaloMode halo = HaloMode::none;
    uint32_t halo_width = 1;
    HaloShape halo_shape = HaloShape::faces;
    Persistence persistence = Persistence::checkpointed;
    std::map<std::string, ClassUse> classes;
    std::array<int32_t, 4> si_exponents{};
    bool output = false;
    std::optional<NeighbourRuleDecl> entries;
    std::string initial;
    bool force = false;
    SrcPos pos;
};

struct BitGroupDecl {
    std::string name;
    uint32_t width = 0;
    std::vector<std::string> values;
    std::vector<std::string> wall_like, not_updated;
    std::optional<NeighbourRuleDecl> rule;
    SrcPos pos;
};

struct FragmentDecl {
    std::string id;
    Stage stage = Stage::guard;
    std::string set;
    std::optional<std::string> file;
    std::vector<std::string> after, before;
    FlavourSet flavours{0b111};
    std::optional<std::string> when;
    std::vector<Access> reads, writes;
    SrcPos pos;
};

struct UseDecl {
    std::string field;
    std::string part;
    std::string where = "own";
    std::vector<std::array<int32_t, 3>> offsets;
    std::array<int32_t, 2> box{0, 0};
    std::vector<std::string> classes;
    std::vector<std::string> by;
    SrcPos pos;
};

enum class PassPhase : uint8_t { finalise, step, geometry };

struct PassDecl {
    std::string name;
    std::string domain;
    std::optional<std::string> file;
    std::optional<std::string> generator;
    std::vector<std::string> after, before;
    std::vector<Access> reads, writes;
    bool order_independent = false;
    std::vector<std::string> initialises;
    std::optional<std::string> write_in_from;
    SrcPos pos;
    std::vector<PassPhase> phases{PassPhase::finalise};
    std::optional<std::string> when;
};

struct LibraryDecl {
    std::string file;
    SrcPos pos;
};

struct LagrangianDecl {
    std::string name;
    struct Attr {
        std::string name, type;
        uint32_t components = 1;
    };
    std::vector<Attr> attributes;
    std::vector<std::string> ghost_attributes;
    uint32_t ghost_reach = 2;
    std::string capacity_param;
    std::string overflow = "stop";
    Persistence persistence = Persistence::checkpointed;
    SrcPos pos;
};

struct Module {
    std::string name;
    std::vector<std::string> requires_, conflicts, provides;
    std::optional<std::string> generator;
    std::vector<ParamDecl> params;
    std::vector<FieldDecl> fields;
    std::vector<SetDecl> sets;
    std::vector<BitGroupDecl> celltypes;
    std::vector<FragmentDecl> fragments;
    std::vector<UseDecl> uses;
    std::vector<PassDecl> passes;
    std::vector<LibraryDecl> libraries;
    std::vector<LagrangianDecl> lagrangian;
    std::vector<SrcPos> lagrangian_pos;
    std::vector<std::string> state;
    std::filesystem::path dir;
    std::filesystem::path manifest;
    SrcPos pos;
    std::map<std::string, std::string> fragment_text;
};

Module parse_manifest(const std::filesystem::path& toml);

}
