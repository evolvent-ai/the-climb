# Stock global_place.tcl calls buffer_ports after PRE_GLOBAL_PLACE_TCL.
# Assign those new IO buffers before the first placer invocation, preserving
# all stock placement arguments. Timing repair can still insert further cells;
# the existing post-placement refresh/refinement handles those separately.
set ::task_noc_global_region_hooks [file dirname [info script]]
if {[llength [info commands task_noc_original_global_placement]] == 0} {
  rename global_placement task_noc_original_global_placement
  proc global_placement {args} {
    source [file join $::task_noc_global_region_hooks refresh_regions.tcl]
    task_noc_original_global_placement {*}$args
  }
}
