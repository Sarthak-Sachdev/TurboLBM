#pragma once

#include <string>
#include <string_view>

#include <toml++/toml.hpp>

#include "model/model.hpp"

namespace turbolbm::sim::ckpt {

std::string to_toml(const model::ModelConfig&);
model::ModelConfig from_toml(std::string_view model_table);
model::ModelConfig from_toml_table(const toml::table& model_table);
std::string quote_toml(std::string_view);

}
