# The pinned resizer does not propagate OpenDB groups to inserted cells. Run
# the same region refresh before each stock legalization in CTS/global route,
# including legalization after setup and hold repair. Keep OpenROAD unchanged.
set ::task_noc_physical_hooks [file dirname [info script]]
if {[llength [info commands task_noc_original_detailed_placement_helper]] == 0} {
  rename detailed_placement_helper task_noc_original_detailed_placement_helper
  proc detailed_placement_helper {args} {
    set task_noc_preserve_placement_status 1
    source [file join $::task_noc_physical_hooks refresh_regions.tcl]
    task_noc_original_detailed_placement_helper {*}$args
    source [file join $::task_noc_physical_hooks check_regions.tcl]
  }
}
