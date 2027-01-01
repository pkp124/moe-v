# moev_add_trace_buffer(<target> <bytes>)
#
# Gives a program a buffer for traces. Another size only needs another link.
function(moev_add_trace_buffer target bytes)
  # Also right when another project uses MoeV.
  set(script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/trace.ld")
  target_link_options(${target} PRIVATE "LINKER:-T,${script}"
                      "LINKER:--defsym=moev_trace_bytes=${bytes}")
  set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${script}")
endfunction()
