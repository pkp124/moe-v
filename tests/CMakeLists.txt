include(MoevAddTest)
find_package(Threads REQUIRED)

moev_add_test(panels)
moev_add_test(kernel_select)
moev_add_test(panel_i8)
moev_add_test(schedule)
target_sources(test_schedule PRIVATE rules_fixture.c)
target_link_libraries(test_schedule PRIVATE MoeV::runtime Threads::Threads)
moev_add_test(rules)
target_sources(test_rules PRIVATE rules_fixture.c)
target_link_libraries(test_rules PRIVATE MoeV::runtime Threads::Threads)
moev_add_test(trace)
target_link_libraries(test_trace PRIVATE MoeV::runtime)
moev_add_trace_buffer(test_trace 1000)
# The same without a buffer.
add_executable(test_trace_off test_trace.c)
target_link_libraries(test_trace_off PRIVATE MoeV::kernels MoeV::runtime moev_compile_options)
add_test(NAME trace_off COMMAND test_trace_off)
moev_add_test(float_math)
target_include_directories(test_float_math PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_float_math PRIVATE m)
moev_add_test(float_ops)
target_sources(test_float_ops PRIVATE plain_moe.c)
target_include_directories(test_float_ops PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_float_ops PRIVATE m)
moev_add_test(moe)
target_sources(test_moe PRIVATE rules_fixture.c moe_fixture.c plain_moe.c)
target_include_directories(test_moe PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_moe PRIVATE MoeV::moe Threads::Threads m)
moev_add_test(attention)
target_sources(test_attention PRIVATE rules_fixture.c attention_fixture.c plain_moe.c)
target_include_directories(test_attention PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_attention PRIVATE MoeV::attention Threads::Threads m)
moev_add_test(load)
target_link_libraries(test_load PRIVATE MoeV::model)
moev_add_test(model)
target_sources(test_model PRIVATE rules_fixture.c synthetic_model.c plain_moe.c)
target_include_directories(test_model PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_model PRIVATE MoeV::moe Threads::Threads)

# One file of packed weights, read at every vector length. The results must be
# the same bytes. Only meaningful where the vector length can be chosen.
if(CMAKE_CROSSCOMPILING_EMULATOR)
  moev_add_shared_weights_test()
endif()

# The converter needs NumPy, and the policy tool PyYAML. Without them, only the tests in C run.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy, yaml"
                  RESULT_VARIABLE packages_missing OUTPUT_QUIET ERROR_QUIET)
endif()
if(NOT Python3_FOUND OR packages_missing)
  message(STATUS "No NumPy or PyYAML: the tests with the converter and with policies are left out")
  return()
endif()

# Loads a converted model. Loading doesn't depend on the vector length.
moev_add_test_executable(print_model)
target_link_libraries(print_model PRIVATE MoeV::model)
# Not the target Python3::Interpreter, which CTest would run in the emulator.
add_test(NAME load_converted
         COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_load.py"
                 ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:print_model>)
set_tests_properties(load_converted PROPERTIES TIMEOUT 120)

# The small random model, as a file and as a part of a program.
include(MoevSmallModel)
moev_add_small_model()

moev_add_test(forward)
target_sources(test_forward PRIVATE rules_fixture.c small_text.c plain_moe.c)
target_include_directories(test_forward PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_forward PRIVATE MoeV::model moev_small_model Threads::Threads)
moev_add_trace_buffer(test_forward 4194304)
# Every policy, with four threads in place of the cores of 2n2w.
include(MoevPolicy)
file(GLOB policies CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/policies/*.yaml")
set(declarations "")
set(addresses "")
foreach(policy IN LISTS policies)
  moev_add_policy(test_forward "${policy}" SYSTEM "${PROJECT_SOURCE_DIR}/systems/2n2w.yaml"
                  MODEL "${MOEV_SMALL_MODEL}")
  get_filename_component(name "${policy}" NAME_WE)
  string(APPEND declarations "extern const moev_schedule ${name};\n")
  string(APPEND addresses "    &${name},\n")
endforeach()
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/all_policies/all_policies.h" CONTENT
"#include \"moev/schedule.h\"
${declarations}static const moev_schedule *const all_policies[] = {
${addresses}};
")
target_include_directories(test_forward PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/all_policies")

moev_add_test_executable(next_tokens)
target_link_libraries(next_tokens PRIVATE MoeV::model Threads::Threads)
# Takes no memory until it is used.
set(MOEV_TRACE_BYTES 67108864 CACHE STRING "Trace buffer of next_tokens, in bytes")
moev_add_trace_buffer(next_tokens ${MOEV_TRACE_BYTES})

# moev_add_reference_test(<name> <weights> <reference> <vlen> [<option>...])
#
# Compares the model's choices with recorded ones. A <vlen> of 0 is the one that the
# test finds.
function(moev_add_reference_test name weights reference vlen)
  if(vlen)
    list(APPEND ARGN --vlen ${vlen})
  endif()
  add_test(NAME ${name}
           COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/olmoe/compare.py"
                   "${weights}" "${CMAKE_CURRENT_SOURCE_DIR}/${reference}" ${ARGN} --
                   ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:next_tokens>)
  set_tests_properties(${name} PROPERTIES TIMEOUT 120)
  if(vlen)
    moev_set_test_vlen(${vlen} ${name})
  endif()
endfunction()

# MoeV's bits never change, so its margins can be compared strictly. They differ by
# 0.0011 at most.
set(small_reference "${MOEV_SMALL_MODEL}" olmoe_small_reference.json)
set(small_options --threads 2 --within 0.003)
if(CMAKE_CROSSCOMPILING_EMULATOR)
  foreach(vlen IN LISTS MOEV_TEST_VLENS)
    moev_add_reference_test(reference.vlen${vlen} ${small_reference} ${vlen} ${small_options})
  endforeach()
else()
  moev_add_reference_test(reference ${small_reference} 0 ${small_options})
endif()

# moev_add_recording_test(<name> <vlen>)
#
# Records a run of the small model and checks the recording.
function(moev_add_recording_test name vlen)
  add_test(NAME ${name}
           COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check_trace.py" --run 3
                   ${vlen} "${MOEV_SMALL_MODEL}"
                   ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:next_tokens>)
  set_tests_properties(${name} PROPERTIES TIMEOUT 120)
  if(vlen)
    moev_set_test_vlen(${vlen} ${name})
  endif()
endfunction()
if(CMAKE_CROSSCOMPILING_EMULATOR)
  foreach(vlen IN LISTS MOEV_TEST_VLENS)
    moev_add_recording_test(record.vlen${vlen} ${vlen})
  endforeach()
else()
  moev_add_recording_test(record 0)
endif()

set(MOEV_OLMOE "" CACHE FILEPATH "The converted OLMoE-1B-7B, to run it as a test")
if(MOEV_OLMOE AND CMAKE_CROSSCOMPILING_EMULATOR)
  foreach(vlen IN ITEMS 256 1024)
    moev_add_reference_test(olmoe.vlen${vlen} "${MOEV_OLMOE}" olmoe_reference.json ${vlen} --save
                            "${CMAKE_CURRENT_BINARY_DIR}/olmoe${vlen}.txt")
    set_tests_properties(olmoe.vlen${vlen} PROPERTIES LABELS "olmoe" TIMEOUT 7200 RUN_SERIAL ON
                                                      FIXTURES_SETUP olmoe_results)
  endforeach()
  add_test(NAME olmoe.same COMMAND ${CMAKE_COMMAND} -E compare_files olmoe256.txt olmoe1024.txt)
  set_tests_properties(olmoe.same PROPERTIES LABELS "olmoe" FIXTURES_REQUIRED olmoe_results)
endif()

# The converter runs on the host only, so one preset is enough.
if(NOT CMAKE_CROSSCOMPILING)
  add_test(NAME convert COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_convert.py")
  add_test(NAME compare COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_compare.py")
  add_test(NAME policy
           COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_policy.py"
                   "${CMAKE_C_COMPILER}" "${PROJECT_SOURCE_DIR}/include"
                   "${PROJECT_SOURCE_DIR}/src/rules.c" "${PROJECT_SOURCE_DIR}/src/schedule.c"
                   "${PROJECT_SOURCE_DIR}/src/trace.c")
  set_tests_properties(policy PROPERTIES TIMEOUT 120)
  add_test(NAME read_trace
           COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_read_trace.py")
endif()
