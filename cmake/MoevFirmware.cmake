# Builds firmware for the systems described in systems/*.yaml and runs it on
# gem5. The riscv repository turns a description into a gem5 system and into
# the C tables and memory map that the firmware is built with.
include(FetchContent)
FetchContent_Declare(
  riscv
  GIT_REPOSITORY https://github.com/pkp124/riscv.git
  GIT_TAG 5b0a266483d25da2887cc9bae16babf775828dcd
  # Only the scripts are used. This folder has no CMakeLists.txt, so the
  # repository's own build is not added.
  SOURCE_SUBDIR platforms/gem5)
FetchContent_MakeAvailable(riscv)
set(MOEV_GEM5_CONFIGS "${riscv_SOURCE_DIR}/platforms/gem5/configs")

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_program(MOEV_GEM5 gem5.opt DOC "gem5 simulator, built for RISC-V")

# moev_add_system(<name>)
#
# Defines moev_system_<name>, which holds everything firmware needs to boot on
# the system in systems/<name>.yaml.
function(moev_add_system name)
  set(description "${PROJECT_SOURCE_DIR}/systems/${name}.yaml")
  set(generated "${CMAKE_CURRENT_BINARY_DIR}/${name}")
  file(GLOB generator_sources CONFIGURE_DEPENDS "${MOEV_GEM5_CONFIGS}/*.py")

  add_custom_command(
    OUTPUT "${generated}/moev_platform.h" "${generated}/moev_platform.c"
           "${generated}/moev_memory.ld"
    COMMAND Python3::Interpreter "${MOEV_GEM5_CONFIGS}/amp_platform.py" --generate "${generated}"
            "${description}"
    DEPENDS "${description}" ${generator_sources}
    COMMENT "Generating the platform files for ${name}"
    VERBATIM)

  add_library(moev_system_${name} OBJECT boot.S baremetal.c "${generated}/moev_platform.c"
                                         "${generated}/moev_platform.h"
                                         "${generated}/moev_memory.ld")
  target_include_directories(moev_system_${name} PUBLIC "${generated}" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(moev_system_${name} PUBLIC MoeV::kernels MoeV::runtime
                        PRIVATE moev_compile_options)
  target_link_options(moev_system_${name} INTERFACE "-L${generated}"
                      "-T${CMAKE_CURRENT_SOURCE_DIR}/firmware.ld")
endfunction()

# moev_add_firmware_test(<name> SYSTEMS <system>...)
#
# Builds <name>.c for each system and registers <name>.<system> with CTest.
# The test passes if every hart returns 0 from hart_main().
function(moev_add_firmware_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SYSTEMS")
  foreach(system IN LISTS arg_SYSTEMS)
    set(target ${name}_${system})
    add_executable(${target} ${name}.c)
    target_link_libraries(${target} PRIVATE moev_system_${system} MoeV::kernels
                                            moev_compile_options)
    if(MOEV_TRACE_BYTES)
      moev_add_trace_buffer(${target} ${MOEV_TRACE_BYTES})
    endif()
    set_target_properties(${target} PROPERTIES SUFFIX ".elf" LINK_DEPENDS
                                               "${CMAKE_CURRENT_SOURCE_DIR}/firmware.ld")
    if(BUILD_TESTING AND MOEV_GEM5)
      add_test(NAME ${name}.${system}
               COMMAND "${MOEV_GEM5}" "--outdir=${CMAKE_CURRENT_BINARY_DIR}/${target}.m5out"
                       "${MOEV_GEM5_CONFIGS}/amp_config.py"
                       "--platform=${PROJECT_SOURCE_DIR}/systems/${system}.yaml"
                       "--cmd=$<TARGET_FILE:${target}>")
      set_tests_properties(${name}.${system} PROPERTIES TIMEOUT 900 LABELS "gem5"
                                                        PASS_REGULAR_EXPRESSION "firmware: PASS"
                                                        FAIL_REGULAR_EXPRESSION "firmware: FAIL")
    endif()
  endforeach()
endfunction()
