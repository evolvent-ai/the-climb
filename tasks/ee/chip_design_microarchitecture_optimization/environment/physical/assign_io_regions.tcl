# The fixed wrapper names each external interface with its router index.
# Physical input/output buffer trees are top-level instances, so hierarchy
# prefixes alone do not assign them to a fence. Follow only buffer/inverter
# arcs, in the direction from each primary interface toward the router logic.
# Global clock/reset ports are not per-router interfaces and are not seeds.
set block [ord::get_db_block]
set seen_nets [dict create]
set io_owners [dict create]
foreach port [$block getBTerms] {
  if {![regexp {_([01])_[io](\[[0-9]+\])?$} [$port getName] _ index]} {continue}
  set direction [$port getIoType]
  if {$direction ni {INPUT OUTPUT}} {error "Unexpected fixed-wrapper port direction"}
  set pending [list [$port getNet]]
  while {[llength $pending]} {
    set net [lindex $pending end]
    set pending [lrange $pending 0 end-1]
    if {$net eq "NULL"} {continue}
    set key [list $index $direction $net]
    if {[dict exists $seen_nets $key]} {continue}
    dict set seen_nets $key 1
    foreach term [$net getITerms] {
      if {[$term getIoType] ne $direction} {continue}
      set inst [$term getInst]
      if {![regexp {^(BUF|INV).*_ASAP7_75t_R$} [[$inst getMaster] getName]]} {continue}
      if {[dict exists $io_owners $inst] && [dict get $io_owners $inst] != $index} {
        error "Buffer tree crosses fixed external interfaces: [$inst getName]"
      }
      dict set io_owners $inst $index
      foreach arc [$inst getITerms] {
        if {[$arc getIoType] in {INPUT OUTPUT} && [$arc getIoType] ne $direction} {
          lappend pending [$arc getNet]
        }
      }
    }
  }
}
set counts {0 0}
dict for {inst index} $io_owners {
  set group [$block findGroup "task_router$index"]
  if {$group eq "NULL"} {error "Missing router fence"}
  if {[$inst getGroup] ne $group} {
    if {[$inst getGroup] ne "NULL"} {error "Conflicting IO buffer ownership"}
    $group addInst $inst
    if {![info exists task_noc_preserve_placement_status]
        || !$task_noc_preserve_placement_status} {
      $inst setPlacementStatus UNPLACED
    }
    lset counts $index [expr {[lindex $counts $index]+1}]
  }
}
puts "TASK_IO_REGION_ASSIGN added_router0=[lindex $counts 0] added_router1=[lindex $counts 1]"
