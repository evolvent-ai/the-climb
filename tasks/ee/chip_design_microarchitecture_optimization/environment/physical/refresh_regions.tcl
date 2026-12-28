# Resizer-created local buffers retain the router hierarchy but do not inherit
# its OpenDB group. Reattach them before subsequent physical optimization.
# Cells outside these canonical router hierarchies retain their flow placement.
set block [ord::get_db_block]
foreach index {0 1} {
  set group [$block findGroup "task_router${index}"]
  if { $group eq "NULL" } { error "Missing fixed router region $index" }
  set added 0
  foreach inst [$block getInsts] {
    set link_property [odb::dbBoolProperty_find $inst task_noc_link_repeater]
    if {$link_property ne "NULL" && [$link_property getValue]} {continue}
    if { [string match "i_floo_nw_router${index}/*" [$inst getName]]
         && [$inst getGroup] ne $group } {
      $group addInst $inst
      # Global refinement needs to initialize the new regional placement.
      # Before detailed legalization retain the existing PLACED status: the
      # pinned negotiation legalizer moves cells but preserves their status.
      if {![info exists task_noc_preserve_placement_status]
          || !$task_noc_preserve_placement_status} {
        $inst setPlacementStatus UNPLACED
      }
      incr added
    }
  }
  puts "TASK_REGION_REFRESH router=$index added=$added"
}
source [file join [file dirname [info script]] assign_io_regions.tcl]
source [file join [file dirname [info script]] repair_buffer_regions.tcl]
source [file join [file dirname [info script]] initialize_region_positions.tcl]
