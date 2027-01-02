include(MoevFirmware)

set(MOEV_TRACE_BYTES 0 CACHE STRING "Trace buffer of every firmware, in bytes. 0: none")

if(BUILD_TESTING AND NOT MOEV_GEM5)
  message(WARNING "gem5.opt not found, so the firmware is built but not tested. Set MOEV_GEM5.")
endif()

# n: a VLEN 256 core, w: a VLEN 1024 core.
set(all_systems 1n 1w 2n 2w 1n1w 2n2w)
foreach(system IN LISTS all_systems)
  moev_add_system(${system})
endforeach()

moev_add_firmware_test(kernel_check SYSTEMS 1n 1n1w)
moev_add_firmware_test(schedule_check SYSTEMS 1n 1n1w)
moev_add_firmware_test(layer_check SYSTEMS 1n 1n1w)
moev_add_firmware_test(attention_check SYSTEMS 1n 1n1w)
moev_add_firmware_test(forward_check SYSTEMS 1n 1n1w)
moev_add_firmware_test(policy_check SYSTEMS 2n2w)
moev_add_firmware_test(exact_core_check SYSTEMS 2n2w)
moev_add_firmware_test(model_check SYSTEMS ${all_systems})
moev_add_firmware_test(kernel_speed SYSTEMS 1n1w)
target_include_directories(kernel_speed_1n1w PRIVATE "${PROJECT_SOURCE_DIR}/src")

# These run what the tests for Linux run.
function(moev_share_test_sources target)
  list(TRANSFORM ARGN PREPEND "${PROJECT_SOURCE_DIR}/tests/")
  target_sources(${target} PRIVATE ${ARGN})
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/tests"
                                               "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(${target} PRIVATE MoeV::moe)
endfunction()
execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy, yaml" RESULT_VARIABLE packages_missing
                OUTPUT_QUIET ERROR_QUIET)
if(packages_missing)
  message(FATAL_ERROR "The firmware contains a small model and policies, which need NumPy and PyYAML.")
endif()
include(MoevSmallModel)
moev_add_small_model()
foreach(system IN ITEMS 1n 1n1w)
  moev_share_test_sources(schedule_check_${system} rules_fixture.c)
  moev_share_test_sources(layer_check_${system} moe_fixture.c plain_moe.c)
  moev_share_test_sources(attention_check_${system} attention_fixture.c plain_moe.c)
  target_link_libraries(attention_check_${system} PRIVATE MoeV::attention)
  moev_share_test_sources(forward_check_${system} small_text.c plain_moe.c)
  target_link_libraries(forward_check_${system} PRIVATE MoeV::model moev_small_model)
endforeach()

# Schedules from policy files. Core 1 of processor 1 is hart 3.
include(MoevPolicy)
set(policies "${PROJECT_SOURCE_DIR}/policies")
foreach(check IN ITEMS policy_check exact_core_check)
  moev_share_test_sources(${check}_2n2w small_text.c plain_moe.c)
  target_link_libraries(${check}_2n2w PRIVATE MoeV::model moev_small_model)
endforeach()
foreach(policy IN ITEMS cluster_per_expert busy_to_fast two_ends work_stealing)
  moev_add_policy(policy_check_2n2w "${policies}/${policy}.yaml"
                  SYSTEM "${PROJECT_SOURCE_DIR}/systems/2n2w.yaml")
endforeach()
moev_add_policy(exact_core_check_2n2w "${policies}/down_only_core.yaml"
                SYSTEM "${PROJECT_SOURCE_DIR}/systems/2n2w.yaml" GROUPS one=p1.c1)
if(NOT MOEV_TRACE_BYTES)
  moev_add_trace_buffer(exact_core_check_2n2w 1048576)
endif()
if(TEST exact_core_check.2n2w)
  set_tests_properties(exact_core_check.2n2w PROPERTIES FIXTURES_SETUP exact_core_trace)
  add_test(NAME exact_core.2n2w
           COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tests/check_trace.py"
                   "${CMAKE_CURRENT_BINARY_DIR}/exact_core_check_2n2w.m5out/moev_trace.bin" 4
                   --only-down 3)
  set_tests_properties(exact_core.2n2w PROPERTIES FIXTURES_REQUIRED exact_core_trace LABELS "gem5")
endif()

# One test always records, and checks the recording.
if(NOT MOEV_TRACE_BYTES)
  moev_add_trace_buffer(forward_check_1n1w 1048576)
endif()
if(TEST forward_check.1n1w)
  set_tests_properties(forward_check.1n1w PROPERTIES FIXTURES_SETUP firmware_trace)
  add_test(NAME trace.1n1w
           COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tests/check_trace.py"
                   "${CMAKE_CURRENT_BINARY_DIR}/forward_check_1n1w.m5out/moev_trace.bin" 2)
  set_tests_properties(trace.1n1w PROPERTIES FIXTURES_REQUIRED firmware_trace LABELS "gem5")
endif()

foreach(system IN LISTS all_systems)
  moev_share_test_sources(model_check_${system} synthetic_model.c plain_moe.c)
endforeach()
