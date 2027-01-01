add_library(moev_kernels STATIC)
add_library(MoeV::kernels ALIAS moev_kernels)

target_sources(
  moev_kernels
  PRIVATE panels.c kernel.c matmul.c float_ops.c kernels/panel_i8_scalar.c
          kernels/float_ops_scalar.c
  PUBLIC FILE_SET HEADERS
         BASE_DIRS "${PROJECT_SOURCE_DIR}/include"
         FILES "${PROJECT_SOURCE_DIR}/include/moev/kernel.h"
               "${PROJECT_SOURCE_DIR}/include/moev/matmul.h"
               "${PROJECT_SOURCE_DIR}/include/moev/panels.h"
               "${PROJECT_SOURCE_DIR}/include/moev/status.h")
target_include_directories(moev_kernels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(moev_kernels PUBLIC c_std_11)
target_link_libraries(moev_kernels PRIVATE $<BUILD_INTERFACE:moev_compile_options>)

if(CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
  set(rvv_sources kernels/panel_i8_v256.c kernels/panel_i8_v1024.c kernels/float_ops_rvv.c)
  target_sources(moev_kernels PRIVATE ${rvv_sources})
  target_compile_definitions(moev_kernels PRIVATE MOEV_HAVE_RVV=1)

  # Only the vector kernels may use vector instructions. Everything else must
  # run on any hart, and the scalar kernel must stay a scalar reference.
  target_compile_options(moev_kernels PRIVATE -march=rv64gc)
  set_property(SOURCE ${rvv_sources} APPEND PROPERTY COMPILE_OPTIONS -march=rv64gcv)
endif()

# Shares tasks between harts. It knows nothing about kernels or the platform.
add_library(moev_runtime STATIC)
add_library(MoeV::runtime ALIAS moev_runtime)

target_sources(
  moev_runtime
  PRIVATE fetch.c rules.c schedule.c trace.c
  PUBLIC FILE_SET HEADERS
         BASE_DIRS "${PROJECT_SOURCE_DIR}/include"
         FILES "${PROJECT_SOURCE_DIR}/include/moev/schedule.h"
               "${PROJECT_SOURCE_DIR}/include/moev/status.h"
               "${PROJECT_SOURCE_DIR}/include/moev/trace.h")
target_compile_features(moev_runtime PUBLIC c_std_11)
target_link_libraries(moev_runtime PRIVATE $<BUILD_INTERFACE:moev_compile_options>)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
  target_compile_options(moev_runtime PRIVATE -march=rv64gc)
endif()

# A whole mixture-of-experts layer.
add_library(moev_moe STATIC)
add_library(MoeV::moe ALIAS moev_moe)

target_sources(
  moev_moe
  PRIVATE moe.c
  PUBLIC FILE_SET HEADERS
         BASE_DIRS "${PROJECT_SOURCE_DIR}/include"
         FILES "${PROJECT_SOURCE_DIR}/include/moev/linear.h"
               "${PROJECT_SOURCE_DIR}/include/moev/moe.h")
target_link_libraries(moev_moe PUBLIC MoeV::kernels MoeV::runtime
                               PRIVATE $<BUILD_INTERFACE:moev_compile_options>)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
  target_compile_options(moev_moe PRIVATE -march=rv64gc)
endif()

# Attention of a layer.
add_library(moev_attention STATIC)
add_library(MoeV::attention ALIAS moev_attention)

target_sources(
  moev_attention
  PRIVATE attention.c products.c
  PUBLIC FILE_SET HEADERS
         BASE_DIRS "${PROJECT_SOURCE_DIR}/include"
         FILES "${PROJECT_SOURCE_DIR}/include/moev/attention.h"
               "${PROJECT_SOURCE_DIR}/include/moev/linear.h")
target_link_libraries(moev_attention PUBLIC MoeV::kernels MoeV::runtime
                                     PRIVATE $<BUILD_INTERFACE:moev_compile_options>)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
  target_compile_options(moev_attention PRIVATE -march=rv64gc)
endif()

# A whole model: loads it from a weights file and runs it.
add_library(moev_model STATIC)
add_library(MoeV::model ALIAS moev_model)

target_sources(
  moev_model
  PRIVATE model.c model_forward.c
  PUBLIC FILE_SET HEADERS
         BASE_DIRS "${PROJECT_SOURCE_DIR}/include"
         FILES "${PROJECT_SOURCE_DIR}/include/moev/model.h")
target_link_libraries(moev_model PUBLIC MoeV::attention MoeV::moe
                                 PRIVATE $<BUILD_INTERFACE:moev_compile_options>)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
  target_compile_options(moev_model PRIVATE -march=rv64gc)
endif()
