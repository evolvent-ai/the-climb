# Constrain each router's external ports near its own region.
set block [ord::get_db_block]
foreach index {0 1} side {left right} interval {5-185 935-1115} {
  set pins {}
  foreach port [$block getBTerms] {
    set name [$port getName]
    if { [regexp [format {_%d_[io](\[[0-9]+\])?$} $index] $name] } {
      lappend pins $name
    }
  }
  set pins [lsort -dictionary $pins]
  set count [llength $pins]
  if { $count == 0 } { error "No external ports found for router $index" }
  set midpoint [expr {$count / 2}]
  set upper [expr {3 * $count / 4}]
  set_io_pin_constraint -pin_names [lrange $pins 0 [expr {$midpoint - 1}]] -region "${side}:5-315"
  set_io_pin_constraint -pin_names [lrange $pins $midpoint [expr {$upper - 1}]] -region "top:$interval"
  set_io_pin_constraint -pin_names [lrange $pins $upper end] -region "bottom:$interval"
}
