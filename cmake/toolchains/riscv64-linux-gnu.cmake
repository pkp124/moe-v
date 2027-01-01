# Cross-compiles for RISC-V Linux and runs the results under QEMU user mode.
# The architecture flags belong to the targets, because the kernels need the
# vector extension and the scalar reference must be built without it.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)

# Clang is the default because GCC 14 copies the sums before every widening add
# in the kernels, and spills registers at VLEN 256. Set CMAKE_C_COMPILER to use
# another compiler. The target triple only matters to Clang.
if(NOT CMAKE_C_COMPILER)
  set(CMAKE_C_COMPILER clang)
endif()
set(CMAKE_C_COMPILER_TARGET riscv64-linux-gnu)
set(CMAKE_ASM_COMPILER "${CMAKE_C_COMPILER}")
set(CMAKE_ASM_COMPILER_TARGET riscv64-linux-gnu)

set(CMAKE_FIND_ROOT_PATH /usr/riscv64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# CTest puts this in front of every test executable. The vector length is not
# set here: each test chooses it through the QEMU_CPU environment variable.
find_program(MOEV_QEMU NAMES qemu-riscv64 qemu-riscv64-static)
if(MOEV_QEMU)
  set(CMAKE_CROSSCOMPILING_EMULATOR "${MOEV_QEMU};-L;/usr/riscv64-linux-gnu")
endif()
