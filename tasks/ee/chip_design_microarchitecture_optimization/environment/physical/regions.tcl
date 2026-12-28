# Provisional pilot geometry. Router region edges are 750 um apart.
set block [ord::get_db_block]
set units [$block getDbUnitsPerMicron]
foreach index {0 1} box {{5 5 185 315} {935 5 1115 315}} {
  set region [odb::dbRegion_create $block "task_router${index}"]
  # OpenDB calls the DEF FENCE type EXCLUSIVE.
  $region setRegionType EXCLUSIVE
  set coords {}
  foreach value $box { lappend coords [expr {round($value * $units)}] }
  odb::dbBox_create $region {*}$coords
  set group [odb::dbGroup_create $region "task_router${index}"]
  set count 0
  foreach inst [$block getInsts] {
    if { [string match "i_floo_nw_router${index}/*" [$inst getName]] } {
      $group addInst $inst
      incr count
    }
  }
  if { $count == 0 } { error "Router $index hierarchy was lost before placement" }
  puts "TASK_REGION router=$index instances=$count rectangle_um=$box"
}
source [file join [file dirname [info script]] align_region_edges.tcl]
source [file join [file dirname [info script]] assign_io_regions.tcl]
