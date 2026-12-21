#include <doctest/doctest.h>

#include <string>

#include "backend/version.hpp"
#include "base/version.hpp"
#include "domain/version.hpp"
#include "model/version.hpp"
#include "sim/version.hpp"
#if defined(TURBOLBM_GRAPHICS) && TURBOLBM_GRAPHICS
#include "render/version.hpp"
#endif

TEST_CASE("each layer reports its name") {
  CHECK(std::string(turbolbm::base::layer_name()) == "base");
  CHECK(std::string(turbolbm::backend::layer_name()) == "backend");
  CHECK(std::string(turbolbm::domain::layer_name()) == "domain");
  CHECK(std::string(turbolbm::model::layer_name()) == "model");
  CHECK(std::string(turbolbm::sim::layer_name()) == "sim");
#if defined(TURBOLBM_GRAPHICS) && TURBOLBM_GRAPHICS
  CHECK(std::string(turbolbm::render::layer_name()) == "render");
#endif
}
