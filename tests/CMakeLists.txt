include(MoevAddTest)
find_package(Threads REQUIRED)

moev_add_test(panels)
moev_add_test(kernel_select)
moev_add_test(panel_i8)
moev_add_test(schedule)
target_link_libraries(test_schedule PRIVATE MoeV::runtime Threads::Threads)
moev_add_test(float_math)
target_include_directories(test_float_math PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_float_math PRIVATE m)
moev_add_test(float_ops)
target_sources(test_float_ops PRIVATE plain_moe.c)
target_include_directories(test_float_ops PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_float_ops PRIVATE m)
moev_add_test(moe)
target_sources(test_moe PRIVATE moe_fixture.c plain_moe.c)
target_include_directories(test_moe PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_moe PRIVATE MoeV::moe Threads::Threads m)
moev_add_test(attention)
target_sources(test_attention PRIVATE attention_fixture.c plain_moe.c)
target_include_directories(test_attention PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_attention PRIVATE MoeV::attention Threads::Threads m)
moev_add_test(load)
target_link_libraries(test_load PRIVATE MoeV::model)
moev_add_test(model)
target_sources(test_model PRIVATE synthetic_model.c plain_moe.c)
target_include_directories(test_model PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_model PRIVATE MoeV::moe Threads::Threads)

# One file of packed weights, read at every vector length. The results must be
# the same bytes. Only meaningful where the vector length can be chosen.
if(CMAKE_CROSSCOMPILING_EMULATOR)
  moev_add_shared_weights_test()
endif()

# The converter needs NumPy. Without it, only the tests in C run.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
                  RESULT_VARIABLE numpy_missing OUTPUT_QUIET ERROR_QUIET)
endif()
if(NOT Python3_FOUND OR numpy_missing)
  message(STATUS "No NumPy: the tests with the converter are left out")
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

# The converter runs on the host only, so one preset is enough.
if(NOT CMAKE_CROSSCOMPILING)
  add_test(NAME convert COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_convert.py")
endif()
