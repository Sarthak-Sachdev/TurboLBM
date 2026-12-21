#pragma once

#include <cstdint>
#include <string>

#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/gen_streaming/slot_tables.hpp"

namespace turbolbm::model::inplace {

struct SetPlan {
    const SetContext& ctx;
    std::string s;
    int q = 0;
    SlotTables tables;
    std::uint64_t np = 0;
    bool one_step = false;

    explicit SetPlan(const SetContext&);
};

std::string ul(std::uint64_t v);

void emit_load_in_function(Emitter&, const SetPlan&);
void emit_load_out_function(Emitter&, const SetPlan&);
void emit_store_function(Emitter&, const SetPlan&);
void emit_store_out_function(Emitter&, const SetPlan&);
void emit_write_in_function(Emitter&, const SetPlan&);
void emit_refile_function(Emitter&, const SetPlan&);

void emit_head(Emitter&, const std::string& head);

void emit_ab_prologue(Emitter&, const SetPlan&);
void emit_nb_prologue(Emitter&, const SetPlan&, bool all);
std::string cell_expr(int dir);
std::string slot_name(int k, int slot);
std::string wall_test(const SetPlan&, int k);
std::string store_address_text(const SetPlan&, unsigned parity, int k, bool select);
std::string load_address_text(const SetPlan&, int k);

void emit_init_value_store(Emitter&, const SetPlan&);

std::string moment_field(const SetPlan&);

void refuse_scalar_init(const SetContext&);

KernelInfo emit_init_kernel_text(Emitter&, const SetContext&, const std::string& module);

}
