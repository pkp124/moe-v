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
target_include_directories(test_float_ops PRIVATE "${PROJECT_SOURCE_DIR}/src")
moev_add_test(moe)
target_sources(test_moe PRIVATE moe_fixture.c plain_moe.c)
target_include_directories(test_moe PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_moe PRIVATE MoeV::moe Threads::Threads m)
moev_add_test(model)
target_sources(test_model PRIVATE synthetic_model.c plain_moe.c)
target_include_directories(test_model PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_model PRIVATE MoeV::moe Threads::Threads)

# One file of packed weights, read at every vector length. The results must be
# the same bytes. Only meaningful where the vector length can be chosen.
if(CMAKE_CROSSCOMPILING_EMULATOR)
  moev_add_shared_weights_test()
endif()

# The converter runs on the host only, so one preset is enough.
find_package(Python3 COMPONENTS Interpreter NumPy)
if(NOT CMAKE_CROSSCOMPILING AND Python3_NumPy_FOUND)
  add_test(NAME convert COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_convert.py")
endif()
