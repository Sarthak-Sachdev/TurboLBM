file(GLOB_RECURSE TURBOLBM_L2_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp)
list(FILTER TURBOLBM_L2_SRC EXCLUDE REGEX "/tests/l2/(blocks|blocks_force|investigate|m4_4|m4_5|m4_9|m5_8|m6_[^/]*|perf_x2)/")
set(TURBOLBM_L2_INC . ../l1 ..)
turbolbm_add_test(turbolbm_l2_tests SOURCES ${TURBOLBM_L2_SRC} INCLUDES ${TURBOLBM_L2_INC} ARGS --test-suite-exclude=matrix,long LABELS l2)
turbolbm_add_test_entry(turbolbm_l2_matrix turbolbm_l2_tests ARGS --test-suite=matrix LABELS matrix)
turbolbm_add_test_entry(turbolbm_l2_long turbolbm_l2_tests ARGS --test-suite=long LABELS matrix)

add_subdirectory(investigate)

turbolbm_add_test(turbolbm_m26_l2_tests GLOB blocks/test_*.cpp INCLUDES ${TURBOLBM_L2_INC} ARGS --test-suite-exclude=matrix,devices2 LABELS l2)
turbolbm_add_test_entry(turbolbm_m26_matrix turbolbm_m26_l2_tests ARGS --test-suite=matrix LABELS matrix)
turbolbm_add_test_entry(turbolbm_m26_devices2 turbolbm_m26_l2_tests ARGS --test-suite=devices2 LABELS devices2 NO_GUARD)

turbolbm_add_test(turbolbm_m4_4_l2 GLOB m4_4/test_*.cpp INCLUDES . m4_4 ../l1 ../l1/m4_1 ../l1/m4_2 ../l1/m4_3 .. LABELS l2)
turbolbm_add_test(turbolbm_m4_9_l2 GLOB m4_9/test_*.cpp INCLUDES . m4_9 ../l1 .. ARGS --test-suite-exclude=matrix LABELS l2)
turbolbm_add_test_entry(turbolbm_m4_9_matrix turbolbm_m4_9_l2 ARGS --test-suite=matrix LABELS matrix)
turbolbm_add_test(turbolbm_m5_8_l2 GLOB m5_8/test_*.cpp INCLUDES . m5_8 ../l1 .. ../l1/m5_5 ../l1/m5_6 ../l1/m5_7 LABELS l2)
turbolbm_add_test(turbolbm_m4_5_l2 GLOB m4_5/test_*.cpp INCLUDES . m4_5 m4_4 ../l1 ../l1/m4_1 ../l1/m4_2 ../l1/m4_3 ../l1/m4_5 .. LABELS l2)

if(TURBOLBM_GRAPHICS)
  turbolbm_add_test(turbolbm_m6_1b_l2 GLOB m6_1b/test_*.cpp INCLUDES . ../l1 ../l1/m6_1b .. ARGS --test-suite-exclude=full LABELS l2)
  turbolbm_add_test_entry(turbolbm_m6_1b_l2_full turbolbm_m6_1b_l2 ARGS --test-suite=full LABELS phys-full)
  turbolbm_add_test(turbolbm_m6_6b_l2 GLOB m6_6b/test_*.cpp INCLUDES . ../l1 ../l1/api ../l1/m5_9 ../l1/m6_6b m6_6b ../l0/m6_6b .. ARGS --test-suite-exclude=full LABELS l2)
  find_package(ZLIB)
  if(ZLIB_FOUND)
    target_link_libraries(turbolbm_m6_6b_l2 PRIVATE ZLIB::ZLIB)
    target_compile_definitions(turbolbm_m6_6b_l2 PRIVATE TURBOLBM_M66B_TEST_ZLIB=1)
  endif()
  turbolbm_add_test_entry(turbolbm_m6_6b_l2_full turbolbm_m6_6b_l2 ARGS --test-suite=full LABELS phys-full)
  turbolbm_add_test(turbolbm_m6_2_img GLOB m6_2/test_img_*.cpp INCLUDES . ../l1 ../l1/m6_1b ../l1/m6_2 ../l0/m6_2 .. LINK turbolbm_sim turbolbm_render LABELS img)
  turbolbm_add_test(turbolbm_m6_3_img GLOB m6_3/test_*.cpp INCLUDES . ../l1 ../l1/m6_1b ../l1/m6_2 ../l1/m6_3 ../l0/m6_2 ../l0/m6_3 .. LINK turbolbm_sim turbolbm_render
                ARGS --test-suite-exclude=full LABELS img)
  turbolbm_add_test_entry(turbolbm_m6_3_img_full turbolbm_m6_3_img ARGS --test-suite=full LABELS phys-full)
  turbolbm_add_test(turbolbm_m6_5_img GLOB m6_5/test_img_*.cpp INCLUDES . ../l1 ../l1/m6_1b ../l1/m6_2 ../l1/m6_5 ../l0/m6_2 ../l0/m6_5 .. LINK turbolbm_sim turbolbm_render
                ARGS --test-suite-exclude=full LABELS img)
  turbolbm_add_test_entry(turbolbm_m6_5_img_full turbolbm_m6_5_img ARGS --test-suite=full LABELS phys-full)
  turbolbm_add_test(turbolbm_m6_4a_img GLOB m6_4a/test_*.cpp INCLUDES . ../l1 ../l1/m6_1b ../l1/m6_2 ../l1/m6_3 ../l1/m6_4a ../l0/m6_2 ../l0/m6_3 ../l0/m6_4a .. LINK turbolbm_sim turbolbm_render LABELS img)
  set(TURBOLBM_M6_4B_L2_INC . m6_4b ../l1 ../l1/m6_1b ../l1/m6_2 ../l1/m6_3 ../l1/m6_4a ../l0/m6_2 ../l0/m6_3 ../l0/m6_4a ../l0/m6_4b ..)
  turbolbm_add_test(turbolbm_m6_4b_img GLOB m6_4b/test_img_*.cpp INCLUDES ${TURBOLBM_M6_4B_L2_INC} LINK turbolbm_sim turbolbm_render LABELS img)
  turbolbm_add_test(turbolbm_m6_4b_l2 GLOB m6_4b/test_l2_*.cpp INCLUDES ${TURBOLBM_M6_4B_L2_INC} LINK turbolbm_sim turbolbm_render ARGS --test-suite-exclude=full LABELS l2)
  turbolbm_add_test_entry(turbolbm_m6_4b_l2_full turbolbm_m6_4b_l2 ARGS --test-suite=full LABELS phys-full)
endif()

turbolbm_add_test(turbolbm_perf_x2_l2 GLOB perf_x2/test_*.cpp perf_x2/harness_*.cpp
              INCLUDES . perf_x2 m4_4 m4_9 m5_8 ../l1 ../l1/m4_1 ../l1/m4_2 ../l1/m4_3 ../l1/m5_5 ../l1/m5_6 ../l1/m5_7 ..
              ARGS --test-suite-exclude=devices2 LABELS l2)
turbolbm_add_test_entry(turbolbm_perf_x2_devices2 turbolbm_perf_x2_l2 ARGS --test-suite=devices2 LABELS devices2 NO_GUARD)
