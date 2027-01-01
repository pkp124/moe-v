# moev_add_trace_buffer(<target> <bytes>)
#
# Gives a program a buffer for traces. Another size only needs another link.
function(moev_add_trace_buffer target bytes)
  target_link_options(${target} PRIVATE "LINKER:-T,${PROJECT_SOURCE_DIR}/src/trace.ld"
                      "LINKER:--defsym=moev_trace_bytes=${bytes}")
  set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${PROJECT_SOURCE_DIR}/src/trace.ld")
endfunction()
