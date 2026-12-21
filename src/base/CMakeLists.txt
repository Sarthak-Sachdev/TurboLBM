file(GLOB_RECURSE TURBOLBM_BASE_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
add_library(turbolbm_base STATIC ${TURBOLBM_BASE_SRC})
target_include_directories(turbolbm_base PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(turbolbm_base PUBLIC turbolbm_warnings)
