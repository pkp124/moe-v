include(MoevFirmware)

if(BUILD_TESTING AND NOT MOEV_GEM5)
  message(WARNING "gem5.opt not found, so the firmware is built but not tested. Set MOEV_GEM5.")
endif()

moev_add_system(1n)
moev_add_system(1n1w)

moev_add_firmware_test(kernel_check SYSTEMS 1n 1n1w)
moev_add_firmware_test(schedule_check SYSTEMS 1n 1n1w)
moev_add_firmware_test(layer_check SYSTEMS 1n 1n1w)
moev_add_firmware_test(kernel_speed SYSTEMS 1n1w)

# The same layers as the tests for Linux.
foreach(system IN ITEMS 1n 1n1w)
  target_sources(layer_check_${system} PRIVATE "${PROJECT_SOURCE_DIR}/tests/moe_fixture.c")
  target_include_directories(layer_check_${system} PRIVATE "${PROJECT_SOURCE_DIR}/tests"
                                                           "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(layer_check_${system} PRIVATE MoeV::moe)
endforeach()
