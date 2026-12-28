# QC alternative: keep every external direction's complete packed channel on
# its physical face. Mapping is from the fixed floo_synth_nw_2tiles wrapper:
# router 0 = North, South, West, Eject; router 1 = North, East, South, Eject.
# Each channel is a descending packed [3:0] array, so element 0 occupies the
# least-significant slice. Require the complete flattened port inventory;
# never infer the stride from a sparse set of surviving signal bits.
set block [ord::get_db_block]
foreach index {0 1} side {left right} interval {5-185 935-1115} {
  set buses [dict create]
  set outer {}
  foreach port [$block getBTerms] {
    set name [$port getName]
    if {[regexp [format {^(floo_(?:req|rsp|wide)_%d_[io])\[([0-9]+)\]$} $index] $name _ bus bit]} {
      dict lappend buses $bus $bit
    } elseif {[regexp [format {_%d_[io](\[[0-9]+\])?$} $index] $name]} {
      lappend outer $name
    }
  }
  if {[dict size $buses] != 6} {error "Expected all six packed channel buses for router $index"}
  set top {}
  set bottom {}
  dict for {bus bits} $buses {
    set bits [lsort -integer $bits]
    set count [llength $bits]
    if {$count == 0 || $count % 4 != 0} {error "Incomplete four-direction channel $bus"}
    set expected 0
    foreach bit $bits {
      if {$bit != $expected} {error "Sparse or duplicated channel bits in $bus"}
      incr expected
    }
    set stride [expr {$count / 4}]
    set south [expr {$index == 0 ? 1 : 2}]
    foreach bit $bits {
      set name [format {%s[%d]} $bus $bit]
      set direction [expr {$bit / $stride}]
      if {$direction == 0} {
        lappend top $name
      } elseif {$direction == $south} {
        lappend bottom $name
      } else {
        lappend outer $name
      }
    }
  }
  set_io_pin_constraint -pin_names $outer -region "${side}:5-315"
  set_io_pin_constraint -pin_names $top -region "top:$interval"
  set_io_pin_constraint -pin_names $bottom -region "bottom:$interval"
  puts "TASK_DIRECTIONAL_PINS router=$index outer=[llength $outer] top=[llength $top] bottom=[llength $bottom]"
}
