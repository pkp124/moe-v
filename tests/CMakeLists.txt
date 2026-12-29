include(MoevAddTest)
find_package(Threads REQUIRED)

moev_add_test(panels)
moev_add_test(kernel_select)
moev_add_test(panel_i8)
moev_add_test(schedule)
target_link_libraries(test_schedule PRIVATE MoeV::runtime Threads::Threads)

# One file of packed weights, read at every vector length. The results must be
# the same bytes. Only meaningful where the vector length can be chosen.
if(CMAKE_CROSSCOMPILING_EMULATOR)
  moev_add_shared_weights_test()
endif()
