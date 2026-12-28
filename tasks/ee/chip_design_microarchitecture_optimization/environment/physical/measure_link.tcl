# Run immediately after importing the synthesized netlist, before physical
# repair inserts buffers and splits logical wires. The fixed pair wrapper
# assigns every candidate router/adapter cell to one of the two hierarchies.
# Each actual electrical net touching both hierarchies is one signal bit;
# fanout and aliases do not multiply its count. Physical acceptance separately
# verifies that the two hierarchies occupy the frozen, separated regions.
set block [ord::get_db_block]
proc task_link_router {inst} {
  if {[regexp {^i_floo_nw_router([01])/} [$inst getName] _ index]} {return $index}
  return -1
}
# Preserve the actual synthesis boundary before EDA creates any repeaters.
# A source cell can never become an unfenced link repeater through naming.
foreach inst [$block getInsts] {
  if {[task_link_router $inst] >= 0} {
    set property [odb::dbBoolProperty_find $inst task_noc_original_router_logic]
    if {$property eq "NULL"} {
      odb::dbBoolProperty_create $inst task_noc_original_router_logic 1
    } else {
      $property setValue 1
    }
  }
}
set excluded_nets [dict create]
foreach name {clk_i rst_ni test_enable_i} {
  set port [$block findBTerm $name]
  if {$port eq "NULL" || [$port getNet] eq "NULL"} {error "Missing fixed control port $name"}
  # test_enable_i is held at zero by the fixed SDC; it is not a signal channel.
  dict set excluded_nets [[$port getNet] getId] $name
}
set counts {0 0}
set excluded [dict create]
set rows {}
foreach net [$block getNets] {
  if {[$net getSigType] in {POWER GROUND}} {continue}
  set sides {}
  set drivers {}
  set bidirectional 0
  foreach term [$net getITerms] {
    set side [task_link_router [$term getInst]]
    if {$side >= 0} {lappend sides $side}
    set direction [$term getIoType]
    if {$direction eq "OUTPUT"} {lappend drivers $term}
    if {$direction eq "INOUT"} {set bidirectional 1}
  }
  if {[lsort -unique $sides] ne {0 1}} {continue}
  if {$bidirectional} {error "Bidirectional cross-router signal in the single-driver NoC"}
  if {[dict exists $excluded_nets [$net getId]]} {
    dict incr excluded [dict get $excluded_nets [$net getId]]
    continue
  }
  if {[llength [$net getBTerms]] != 0} {
    error "Cross-router signal also reaches an external port: [$net getName]"
  }
  if {[llength $drivers] != 1} {
    error "Cross-router signal lacks a unique driver: [$net getName]"
  }
  set driver [lindex $drivers 0]
  set pin [$driver getMTerm]
  set sta_pin [sta::find_pin "[[$driver getInst] getName]/[$pin getName]"]
  if {$sta_pin eq "NULL"} {error "Cannot resolve the cross-router signal's STA driver"}
  # The pinned STA propagator recognizes tied outputs and constants reached
  # through buffers/gates, independently of cell names or candidate RTL labels.
  if {[sta::pin_sim_logic_value $sta_pin] in {0 1}} {
    dict incr excluded constant
    continue
  }
  if {[sta::is_clock $sta_pin]} {dict incr excluded clock; continue}
  set side [task_link_router [$driver getInst]]
  if {$side < 0} {error "Unowned cross-router signal driver: [$net getName]"}
  lset counts $side [expr {[lindex $counts $side] + 1}]
  # TSV detail is private/local diagnostic evidence, not loop-test feedback.
  lappend rows "$side\t[$net getName]\t[[$driver getInst] getName]/[$pin getName]"
}
set total [expr {[lindex $counts 0] + [lindex $counts 1]}]
if {$total <= 0} {error "No independent cross-router signal bits"}
set file [open $::env(REPORTS_DIR)/task_link_bits.tsv w]
puts $file "driver_router\tnet\tdriver_pin"
puts $file [join [lsort $rows] \n]
close $file
set file [open $::env(REPORTS_DIR)/task_link_measurements.json w]
puts $file [format {{"stage":"post_synthesis_pre_repair","link_bits":%d,"directions":[%s],"physical_acceptance_checked":false}} \
  $total [join $counts ,]]
close $file
puts "TASK_LINK_BITS total=$total directions=$counts excluded=$excluded"
