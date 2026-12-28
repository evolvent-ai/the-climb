# Keep the public 750-um boundary boxes, but place cells only on complete sites
# contained within them. The legalizer otherwise rounds partial edge sites
# outward, disagreeing with its own geometric region check by a few nanometers.
set block [ord::get_db_block]
set units [$block getDbUnitsPerMicron]
set row [lindex [$block getRows] 0]
set site [$row getSite]
set rowbox [$row getBBox]
set origin [list [$rowbox xMin] [$rowbox yMin]]
set pitch [list [$site getWidth] [$site getHeight]]
foreach index {0 1} outer {{5 5 185 315} {935 5 1115 315}} {
  set region [$block findRegion "task_router$index"]
  if {$region eq "NULL"} {error "Missing fixed router region"}
  set coords {}
  for {set axis 0} {$axis < 4} {incr axis} {
    set o [lindex $origin [expr {$axis % 2}]]
    set p [lindex $pitch [expr {$axis % 2}]]
    set bound [expr {round([lindex $outer $axis]*$units)}]
    set q [expr {double($bound-$o)/$p}]
    set tick [expr {$axis < 2 ? ceil($q) : floor($q)}]
    lappend coords [expr {int($o+$tick*$p)}]
  }
  # dbBox::destroy is a no-op for REGION-owned boxes in the pinned OpenDB.
  # Recreate the region through its owning API; preserve its groups and direct
  # instance assignments. Adding another overlapping box changes fence checks.
  set boundaries [$region getBoundaries]
  set actual {}
  if {[llength $boundaries] == 1} {
    set boundary [lindex $boundaries 0]
    set actual [list [$boundary xMin] [$boundary yMin] [$boundary xMax] [$boundary yMax]]
  }
  if {$actual ne $coords} {
    set groups [$region getGroups]
    set instances [$region getRegionInsts]
    set kind [$region getRegionType]
    odb::dbRegion_destroy $region
    set region [odb::dbRegion_create $block "task_router$index"]
    $region setRegionType $kind
    odb::dbBox_create $region {*}$coords
    foreach group $groups {$region addGroup $group}
    foreach inst $instances {$region addInst $inst}
  }
  set boundaries [$region getBoundaries]
  if {[llength $boundaries] != 1} {error "Expected one router fence rectangle"}
  set boundary [lindex $boundaries 0]
  set actual [list [$boundary xMin] [$boundary yMin] [$boundary xMax] [$boundary yMax]]
  if {$actual ne $coords} {error "Router fence readback does not match site grid"}
  set group [$block findGroup "task_router$index"]
  if {$group eq "NULL" || [$group getRegion] ne $region} {
    error "Router group lost its fence assignment"
  }
  puts "TASK_REGION_GRID router=$index box_dbu=$coords outer_um=$outer"
}
