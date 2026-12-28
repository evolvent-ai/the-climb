# Run after OpenRCX extraction and OpenSTA SPEF loading. This produces raw
# trusted measurements; acceptance also requires routing, IO, hold and geometry
# checks in the evaluator. A measurement file alone is never a valid point.
# ORFS sets this variable in final_outputs.tcl at global scope. Its POST hook
# is sourced from source_env_var_if_exists, so an unqualified lookup would
# inspect that procedure's locals and reject a successfully extracted design.
if { ![info exists ::final_parasitics] || $::final_parasitics ne "rcx" } {
  error "NoC measurements require detailed-route OpenRCX parasitics"
}
if { ![file exists "$::env(RESULTS_DIR)/6_final.spef"] } {
  error "Missing extracted SPEF"
}
source [file join [file dirname [info script]] check_regions.tcl]
set clocks [all_clocks]
if { [llength $clocks] != 1 } { error "The frozen NoC design has one clock domain" }
set clk [lindex $clocks 0]
if { [get_name $clk] ne "clk" || ![get_property $clk is_propagated] } {
  error "Expected the propagated NoC clock"
}
if { [llength [all_registers -level_sensitive]] != 0 } {
  error "Level-sensitive latches are outside the fixed timing contract"
}
# Include both full-cycle and half-cycle register paths. The pinned built-in
# minimum-period calculation omits paths launched and captured on opposite
# clock edges. The helper includes setup, uncertainty and skew through slack,
# omits IO, and returns seconds independently of Liberty display units.
source [file join [file dirname [info script]] register_period.tcl]
set seconds [task_register_min_period $clk]
if { !($seconds > 0.0 && $seconds < 1.0) } { error "Invalid minimum clock period" }
set delay_ps [expr {$seconds * 1e12}]
report_clock_min_period -clocks clk
report_checks -path_delay max -from [all_registers -clock clk -clock_pins] \
  -to [all_registers -clock clk -data_pins] -format full_clock_expanded -digits 6 \
  > $::env(REPORTS_DIR)/task_register_setup.rpt
report_checks -path_delay min -format full_clock_expanded -digits 6 \
  > $::env(REPORTS_DIR)/task_hold.rpt
report_checks -path_delay max -from [all_inputs -no_clocks] -format full_clock_expanded -digits 6 \
  > $::env(REPORTS_DIR)/task_input_setup.rpt
report_checks -path_delay max -to [all_outputs] -format full_clock_expanded -digits 6 \
  > $::env(REPORTS_DIR)/task_output_setup.rpt
set timing_sanity [check_setup -verbose > $::env(REPORTS_DIR)/task_check_setup.rpt]
# The internal API reports seconds. Global max/min slack includes constrained
# IO paths as well as register paths; the reports above keep them inspectable.
set setup_slack_ps [expr {1e12 * [sta::worst_slack_cmd max]}]
set hold_slack_ps [expr {1e12 * [sta::worst_slack_cmd min]}]
foreach value [list $setup_slack_ps $hold_slack_ps] {
  if {!($value > -1e15 && $value < 1e15)} {error "Invalid timing slack"}
}
set routed [design_is_routed]

# Sum the implemented standard cells, including repair/clock/link/interface
# cells. Filler and tap cells are physical-only and have no logic footprint;
# counting them would turn A into a fixed-floorplan-area surrogate.
set excluded [find_physical_only_masters]
set block [ord::get_db_block]
set units [$block getDbUnitsPerMicron]
set counts [dict create]
set area_um2 0.0
set cells 0
foreach inst [$block getInsts] {
  set master [$inst getMaster]
  set name [$master getName]
  if { $name in $excluded } { continue }
  if { [$master isBlock] } { error "Unexpected macro in the standard-cell NoC design" }
  dict incr counts $name
  incr cells
  set area_um2 [expr {$area_um2 + double([$master getWidth]) * [$master getHeight] / $units / $units}]
}
if { $area_um2 <= 0 } { error "Empty physical implementation" }
set file [open $::env(REPORTS_DIR)/task_cell_counts.tsv w]
dict for {name count} $counts { puts $file "$name\t$count" }
close $file
set file [open $::env(REPORTS_DIR)/task_physical_measurements.json w]
puts $file [format {{"area_um2":%.12g,"delay_ps":%.12g,"counted_standard_cells":%d,"setup_slack_ps":%.12g,"hold_slack_ps":%.12g,"timing_constraints_ok":%s,"all_nets_routed":%s,"parasitics":"rcx","acceptance_checked":false}} \
  $area_um2 $delay_ps $cells $setup_slack_ps $hold_slack_ps \
  [expr {$timing_sanity ? "true" : "false"}] [expr {$routed ? "true" : "false"}]]
close $file
