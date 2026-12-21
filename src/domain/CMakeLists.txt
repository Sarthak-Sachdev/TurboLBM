file(GLOB_RECURSE TURBOLBM_DOMAIN_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
add_library(turbolbm_domain STATIC ${TURBOLBM_DOMAIN_SRC})
target_include_directories(turbolbm_domain PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(turbolbm_domain PUBLIC turbolbm_backend)
