cmake_minimum_required(VERSION 3.25)

project(
  MoeV
  VERSION 0.1.0
  DESCRIPTION "Mixture-of-experts inference across RISC-V cores with different vector lengths"
  LANGUAGES C ASM)

option(MOEV_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ${PROJECT_IS_TOP_LEVEL})
set(MOEV_SANITIZE "" CACHE STRING "Sanitizers to build with, such as address,undefined or thread")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(MoevCompileOptions)
include(MoevTrace)

add_subdirectory(src)

if(PROJECT_IS_TOP_LEVEL)
  include(CTest) # defines BUILD_TESTING and calls enable_testing()
  if(CMAKE_SYSTEM_NAME STREQUAL "Generic")
    add_subdirectory(firmware)
  elseif(BUILD_TESTING)
    add_subdirectory(tests)
  endif()
endif()
