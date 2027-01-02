# moev_add_policy(<target> <policy> SYSTEM <file> [MODEL <weights>] [GROUPS <name>=<cores>...])
#
# Adds a schedule policy (docs/policies.md) to a program, as tables for one system. The
# program declares it as `extern const moev_schedule <name>;`, with the name in the file.
# GROUPS names the exact cores of a group. Needs Python with PyYAML. The report is stored
# next to the tables.
function(moev_add_policy target policy)
  cmake_parse_arguments(PARSE_ARGV 2 arg "" "SYSTEM;MODEL" "GROUPS")
  if(NOT arg_SYSTEM OR arg_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "moev_add_policy: SYSTEM is missing, or an argument is unknown")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(tool "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tools/policy.py")
  get_filename_component(policy "${policy}" ABSOLUTE)
  get_filename_component(name "${policy}" NAME_WE)
  get_filename_component(folder "${policy}" DIRECTORY)
  file(GLOB others CONFIGURE_DEPENDS "${folder}/*.yaml") # for `use`
  set(out "${CMAKE_CURRENT_BINARY_DIR}/${target}.policies/${name}")
  set(options --system "${arg_SYSTEM}")
  if(arg_MODEL)
    list(APPEND options --model "${arg_MODEL}")
  endif()
  foreach(group IN LISTS arg_GROUPS)
    list(APPEND options --group "${group}")
  endforeach()
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${target}.policies")
  add_custom_command(
    OUTPUT "${out}.c"
    BYPRODUCTS "${out}.txt"
    COMMAND "${Python3_EXECUTABLE}" "${tool}" "${policy}" ${options} -o "${out}.c" --report
            "${out}.txt"
    DEPENDS "${tool}" "${arg_SYSTEM}" ${arg_MODEL} ${others}
    COMMENT "Making the tables of policy ${name}"
    VERBATIM)
  target_sources(${target} PRIVATE "${out}.c")
endfunction()
