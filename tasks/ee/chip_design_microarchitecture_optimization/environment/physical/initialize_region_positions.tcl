# Initialize cells inside their assigned fence before stock legalization.
# Link repeaters have no router group. The tool still resolves rows, padding,
# orientation and overlap, and the original geometry checks remain mandatory.
set block [ord::get_db_block]
foreach index {0 1} {
  set group [$block findGroup "task_router${index}"]
  if {$group eq "NULL"} {error "Missing fixed router group"}
  set boxes [[$group getRegion] getBoundaries]
  if {[llength $boxes] != 1} {error "Expected one fixed router rectangle"}
  set box [lindex $boxes 0]
  set count 0
  foreach inst [$group getInsts] {
    set bounds [$inst getBBox]
    set width [expr {[$bounds xMax] - [$bounds xMin]}]
    set height [expr {[$bounds yMax] - [$bounds yMin]}]
    set x [$bounds xMin]
    set y [$bounds yMin]
    set nx [expr {max([$box xMin], min($x, [$box xMax] - $width))}]
    set ny [expr {max([$box yMin], min($y, [$box yMax] - $height))}]
    if {$x != $nx || $y != $ny} {
      if {[$inst isFixed]} {error "Fixed cell outside its frozen router region"}
      $inst setLocation $nx $ny
      incr count
    }
  }
  puts "TASK_REGION_INITIALIZE router=$index moved=$count"
}
