#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/modules/manifest.hpp"

namespace turbolbm::model {

struct BitGroupRequest {
    std::string name;
    std::uint32_t width = 0;
    std::vector<std::string> values;
    std::vector<std::string> wall_like, not_updated;
    std::string module;
};

struct BitGroup {
    std::string name;
    std::uint32_t offset = 0, width = 0;
    std::vector<std::string> values;
    std::string module;
    std::uint32_t mask() const;
    std::uint32_t code(std::string_view value) const;
};

class CelltypeLayout {
public:
    static CelltypeLayout allocate(std::span<const BitGroupRequest>);
    const BitGroup* find(std::string_view name) const;
    std::span<const BitGroup> groups() const;
    std::uint32_t bits_used() const;
    Elem elem() const;
    std::string to_text() const;
    static CelltypeLayout from_text(std::string_view);

private:
    std::vector<BitGroup> groups_;
};

struct CellCondition { std::string group, value; };
struct SetKinds { std::string set; std::vector<CellCondition> wall_like, skipped; };

bool is_wall_like(const SetKinds&, const CelltypeLayout&, std::uint32_t word);
bool is_updated(const SetKinds&, const CelltypeLayout&, std::uint32_t word);

std::string predicate_source(const SetKinds&, const CelltypeLayout&);

std::string upper_ident(const std::string&);
const char* celltype_c_type(Elem);
std::string hex_literal(std::uint32_t, Elem);

}
