file(GLOB_RECURSE TURBOLBM_L3_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cpp)
list(FILTER TURBOLBM_L3_SRC EXCLUDE REGEX "/m4_4/|/m4_10/|/m5_10/")
turbolbm_add_test(turbolbm_l3_tests SOURCES ${TURBOLBM_L3_SRC} INCLUDES . ../l2 ../l1 .. ARGS --test-suite-exclude=full,freeze LABELS l3)
turbolbm_add_test_entry(turbolbm_l3_full turbolbm_l3_tests ARGS --test-suite=full LABELS phys-full)
turbolbm_add_test_entry(turbolbm_l3_freeze turbolbm_l3_tests ARGS --test-suite=freeze LABELS phys-freeze)

turbolbm_add_test(turbolbm_m4_4_l3 GLOB m4_4/test_*.cpp INCLUDES . ../l2 ../l1 ../l1/m4_1 ../l1/m4_2 .. ARGS --test-suite=full LABELS phys-full)

turbolbm_add_test(turbolbm_m4_10_l3 GLOB m4_10/test_*.cpp INCLUDES m4_10 . ../l2 ../l2/m4_9 ../l1 ../l1/m4_1 ../l1/m4_2 ../l1/m4_3 ../l1/m4_5 ../l1/m4_7 ../l1/m4_8 .. LABELS l3)

turbolbm_add_test(turbolbm_m5_10_l3 GLOB m5_10/test_*.cpp INCLUDES . m5_10 ../l2 ../l2/m5_8 ../l1 .. ../l1/m5_5 ../l1/m5_6 ../l1/m5_7 LABELS l3)
