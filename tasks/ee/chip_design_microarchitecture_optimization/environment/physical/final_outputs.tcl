# Delete routing obstructions for final DEF
source $::env(SCRIPTS_DIR)/formal_check.tcl
source $::env(SCRIPTS_DIR)/deleteRoutingObstructions.tcl
deleteRoutingObstructions

write_def $::env(RESULTS_DIR)/6_final.def
write_verilog $::env(RESULTS_DIR)/6_final.v \
  -remove_cells [find_physical_only_masters]

if { $::env(LEC_CHECK) || $::env(SEC_CHECK) } {
  write_lec_verilog 6_final_lec.v
}

# Isolated prototype: retain this OpenROAD process and DB for RCX/STA.
# This boundary follows completed write_def/write_verilog/write_lec_verilog.
if {!$::env(LEC_CHECK) || $::env(SEC_CHECK)} {
  error "Prototype supports only the current LEC-on/SEC-off profile"
}
set overlap_dir [file dirname [info script]]
set branch_pipe [open [list | /usr/bin/python3 $overlap_dir/branches.py] r]
try {
# Run extraction and STA
if {
  [env_var_exists_and_non_empty RCX_RULES]
  && !$::env(SKIP_DETAILED_ROUTE)
} {
  # RCX section
  define_process_corner -ext_model_index 0 X
  set_extraction_rules_file $::env(RCX_RULES)
  extract_parasitics

  # Write Spef
  write_spef $::env(RESULTS_DIR)/6_final.spef
  file delete $::env(DESIGN_NAME).totCap

  # Read Spef for OpenSTA
  read_spef $::env(RESULTS_DIR)/6_final.spef
  set final_parasitics rcx

  # Static IR drop analysis
  if { [env_var_exists_and_non_empty PWR_NETS_VOLTAGES] } {
    dict for {pwrNetName pwrNetVoltage} $::env(PWR_NETS_VOLTAGES) {
      set_pdnsim_net_voltage -net ${pwrNetName} -voltage ${pwrNetVoltage}
      analyze_power_grid -net ${pwrNetName} \
        -error_file $::env(REPORTS_DIR)/${pwrNetName}.rpt
    }
  } else {
    puts "IR drop analysis for power nets is skipped because PWR_NETS_VOLTAGES is undefined"
  }
  if { [env_var_exists_and_non_empty GND_NETS_VOLTAGES] } {
    dict for {gndNetName gndNetVoltage} $::env(GND_NETS_VOLTAGES) {
      set_pdnsim_net_voltage -net ${gndNetName} -voltage ${gndNetVoltage}
      analyze_power_grid -net ${gndNetName} \
        -error_file $::env(REPORTS_DIR)/${gndNetName}.rpt
    }
  } else {
    puts "IR drop analysis for ground nets is skipped because GND_NETS_VOLTAGES is undefined"
  }
} else {
  puts "OpenRCX is not enabled for this platform."
  puts "Falling back to global route-based estimates."
  log_cmd estimate_parasitics -global_routing
  set final_parasitics global_routing
}
write_endpoint_slack 6_final $final_parasitics

report_cell_usage

report_metrics 6 "finish"

source_step_tcl POST FINAL_REPORT

# Save a final image if openroad is compiled with the gui
if { [ord::openroad_gui_compiled] } {
  gui::show "source $::env(SCRIPTS_DIR)/save_images.tcl" false
}

} on error {message options} {
  foreach branch_pid [pid $branch_pipe] { catch {exec kill -TERM $branch_pid} }
  catch {close $branch_pipe}
  return -options $options $message
}
# close waits and propagates CHILDSTATUS; no completed report before both join.
close $branch_pipe
