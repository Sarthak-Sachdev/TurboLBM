#pragma once

#include <set>
#include <string>
#include <string_view>

namespace turbolbm::model {

std::string strip_comments_and_strings(std::string_view text);

std::set<std::string> identifier_tokens(std::string_view text);

}
