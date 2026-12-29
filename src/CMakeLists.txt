add_library(moev_kernels STATIC)
add_library(MoeV::kernels ALIAS moev_kernels)

target_sources(
  moev_kernels
  PRIVATE panels.c kernel.c matmul.c kernels/panel_i8_scalar.c
  PUBLIC FILE_SET HEADERS
         BASE_DIRS "${PROJECT_SOURCE_DIR}/include"
         FILES "${PROJECT_SOURCE_DIR}/include/moev/kernel.h"
               "${PROJECT_SOURCE_DIR}/include/moev/matmul.h"
               "${PROJECT_SOURCE_DIR}/include/moev/panels.h")
target_include_directories(moev_kernels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(moev_kernels PUBLIC c_std_11)
target_link_libraries(moev_kernels PRIVATE $<BUILD_INTERFACE:moev_compile_options>)

if(CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
  set(rvv_sources kernels/panel_i8_v256.c kernels/panel_i8_v1024.c)
  target_sources(moev_kernels PRIVATE ${rvv_sources})
  target_compile_definitions(moev_kernels PRIVATE MOEV_HAVE_RVV=1)

  # Only the vector kernels may use vector instructions. Everything else must
  # run on any hart, and the scalar kernel must stay a scalar reference.
  target_compile_options(moev_kernels PRIVATE -march=rv64gc)
  set_property(SOURCE ${rvv_sources} APPEND PROPERTY COMPILE_OPTIONS -march=rv64gcv)
endif()
