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
moev_add_test(moe)
target_sources(test_moe PRIVATE moe_fixture.c)
target_include_directories(test_moe PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_moe PRIVATE MoeV::moe Threads::Threads m)

# One file of packed weights, read at every vector length. The results must be
# the same bytes. Only meaningful where the vector length can be chosen.
if(CMAKE_CROSSCOMPILING_EMULATOR)
  moev_add_shared_weights_test()
endif()
