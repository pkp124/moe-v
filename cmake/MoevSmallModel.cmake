# moev_add_small_model()
#
# Makes the weights file of the small random model. Sets MOEV_SMALL_MODEL to its path
# and defines moev_small_model, which puts the file into a program.
function(moev_add_small_model)
  set(converter "${PROJECT_SOURCE_DIR}/tools/olmoe/convert.py")
  set(file "${CMAKE_CURRENT_BINARY_DIR}/small.moev")
  add_custom_command(
    OUTPUT "${file}"
    COMMAND "${Python3_EXECUTABLE}" "${converter}" random "${file}"
    DEPENDS "${converter}"
    COMMENT "Making the small random model"
    VERBATIM)
  set(source "${PROJECT_SOURCE_DIR}/tests/small_model.S")
  set_source_files_properties("${source}" PROPERTIES OBJECT_DEPENDS "${file}" COMPILE_DEFINITIONS
                                                     "MOEV_SMALL_MODEL=\"${file}\"")
  add_library(moev_small_model OBJECT "${source}" "${file}")
  set(MOEV_SMALL_MODEL "${file}" PARENT_SCOPE)
endfunction()
