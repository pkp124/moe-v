# Vector lengths, in bits, that CTest runs every test at under QEMU. 128 checks
# the scalar fallback and 512 checks a length without a kernel of its own.
set(MOEV_TEST_VLENS 128 256 512 1024 CACHE STRING "Vector lengths to test under QEMU")

# Fails configuration early if RISC-V tests could not run at all.
if(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  message(FATAL_ERROR "No emulator to run the tests. Install qemu-user or set BUILD_TESTING=OFF.")
endif()

function(moev_add_test_executable name)
  add_executable(${name} ${name}.c)
  target_link_libraries(${name} PRIVATE MoeV::kernels moev_compile_options)
endfunction()

# Sets the vector length of the emulated hart for the given tests.
function(moev_set_test_vlen vlen)
  set_tests_properties(
    ${ARGN} PROPERTIES ENVIRONMENT "QEMU_CPU=rv64,v=true,vext_spec=v1.0,vlen=${vlen},elen=64"
                       LABELS "vlen${vlen}")
endfunction()

# moev_add_test(<name>)
#
# Builds test_<name>.c. Under QEMU it is registered once per vector length as
# <name>.vlen<N>, and is told N so that it fails if the emulator ignored it.
# Elsewhere it is registered once and uses the vector length it finds.
function(moev_add_test name)
  moev_add_test_executable(test_${name})
  if(CMAKE_CROSSCOMPILING_EMULATOR)
    foreach(vlen IN LISTS MOEV_TEST_VLENS)
      add_test(NAME ${name}.vlen${vlen} COMMAND test_${name} ${vlen})
      moev_set_test_vlen(${vlen} ${name}.vlen${vlen})
      set_tests_properties(${name}.vlen${vlen} PROPERTIES TIMEOUT 120)
    endforeach()
  else()
    add_test(NAME ${name} COMMAND test_${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 120)
  endif()
endfunction()

# shared_weights.pack writes the weights once, shared_weights.run.vlen<N> uses
# them at each vector length, and shared_weights.same.vlen<N> compares results.
function(moev_add_shared_weights_test)
  moev_add_test_executable(shared_weights)
  list(GET MOEV_TEST_VLENS 0 base)
  set(dir "${CMAKE_CURRENT_BINARY_DIR}/shared_weights_data")
  file(MAKE_DIRECTORY "${dir}")

  add_test(NAME shared_weights.pack COMMAND shared_weights pack "${dir}/weights.bin")
  moev_set_test_vlen(${base} shared_weights.pack)
  set_tests_properties(shared_weights.pack PROPERTIES FIXTURES_SETUP packed_weights)

  foreach(vlen IN LISTS MOEV_TEST_VLENS)
    set(run shared_weights.run.vlen${vlen})
    add_test(NAME ${run} COMMAND shared_weights run "${dir}/weights.bin" "${dir}/out${vlen}.bin"
                                 ${vlen})
    moev_set_test_vlen(${vlen} ${run})
    set_tests_properties(${run} PROPERTIES FIXTURES_REQUIRED packed_weights FIXTURES_SETUP
                                                                            result${vlen})
    if(NOT vlen EQUAL base)
      set(same shared_weights.same.vlen${vlen})
      add_test(NAME ${same} COMMAND ${CMAKE_COMMAND} -E compare_files "${dir}/out${base}.bin"
                                    "${dir}/out${vlen}.bin")
      set_tests_properties(${same} PROPERTIES FIXTURES_REQUIRED "result${base};result${vlen}"
                                              LABELS "vlen${vlen}")
    endif()
  endforeach()
endfunction()
