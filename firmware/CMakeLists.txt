include(MoevFirmware)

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
foreach(system IN ITEMS 1n 1n1w)
  moev_share_test_sources(layer_check_${system} moe_fixture.c plain_moe.c)
  moev_share_test_sources(attention_check_${system} attention_fixture.c plain_moe.c)
  target_link_libraries(attention_check_${system} PRIVATE MoeV::attention)
endforeach()
foreach(system IN LISTS all_systems)
  moev_share_test_sources(model_check_${system} synthetic_model.c plain_moe.c)
endforeach()
