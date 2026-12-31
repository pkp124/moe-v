# Private build settings, shared by the library and the tests. Nothing here
# reaches a project that links to MoeV::kernels.
add_library(moev_compile_options INTERFACE)
target_compile_features(moev_compile_options INTERFACE c_std_11)
target_compile_options(
  moev_compile_options
  INTERFACE -Wall
            -Wextra
            -Wpedantic
            -Wshadow
            -Wconversion
            -Wstrict-prototypes
            # Merging a multiply and an add changes results, and only some targets do it.
            -ffp-contract=off
            # Lets a square root be one instruction, without the C library.
            -fno-math-errno
            $<$<BOOL:${MOEV_WARNINGS_AS_ERRORS}>:-Werror>)

if(MOEV_SANITIZE)
  set(sanitizers "-fsanitize=${MOEV_SANITIZE}" -fno-sanitize-recover=all)
  target_compile_options(moev_compile_options INTERFACE ${sanitizers} -fno-omit-frame-pointer)
  target_link_options(moev_compile_options INTERFACE ${sanitizers})
endif()
