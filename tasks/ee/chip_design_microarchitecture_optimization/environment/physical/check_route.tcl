# Run in the detailed router process: its final DRC count is not preserved by
# reopening the ODB in a separate process. OpenROAD errors if routing has not
# actually run. This is distinct from the final KLayout rule-deck check.
source [file join [file dirname [info script]] check_regions.tcl]
set drc_errors [detailed_route_num_drvs]
set routed [design_is_routed]
check_placement -verbose
set output [open $::env(REPORTS_DIR)/task_detailed_route.json w]
puts $output [format {{"stage":"detailed_route","drc_errors":%d,"all_nets_routed":%s,"placement_ok":true,"geometry_ok":true}} \
  $drc_errors [expr {$routed ? "true" : "false"}]]
close $output
if {$drc_errors != 0 || !$routed} {
  error "The NoC physical point failed detailed-route acceptance"
}
