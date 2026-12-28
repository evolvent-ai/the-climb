# Effective minimum period for the fixed single 50%-duty clock. Restrict path
# endpoints to edge-triggered registers, so IO delay does not define D.
# Unlike report_clock_min_period, this also covers rise/fall and fall/rise
# paths, including a register clock reached through a clock inverter.
proc task_register_min_period {clk} {
  set period [sta::time_ui_sta [get_property $clk period]]
  foreach edge {rise fall} {
    set sources($edge) [all_registers -edge_triggered -${edge}_clock $clk -clock_pins]
    set endpoints($edge) [all_registers -edge_triggered -${edge}_clock $clk -data_pins]
  }
  set minimum 0.0
  set examined 0
  foreach launch {rise fall} {
    foreach capture {rise fall} {
      if {[llength $sources($launch)] == 0 || [llength $endpoints($capture)] == 0} {
        continue
      }
      set paths [find_timing_paths -from $sources($launch) -to $endpoints($capture) \
        -path_delay max -sort_by_slack -group_path_count 1 -endpoint_path_count 1]
      set fraction [expr {$launch eq $capture ? 1.0 : 0.5}]
      foreach path $paths {
        if {[get_property $path startpoint_clock] ne $clk
            || [get_property $path endpoint_clock] ne $clk} {
          error "Unexpected clock domain in register timing measurement"
        }
        set slack [sta::time_ui_sta [get_property $path slack]]
        set required [expr {$period - $slack / $fraction}]
        set minimum [expr {max($minimum, $required)}]
        incr examined
        puts "TASK_REGISTER_PERIOD launch=$launch capture=$capture fraction=$fraction required_s=$required"
      }
    }
  }
  if {$examined == 0 || !($minimum > 0.0 && $minimum < 1.0)} {
    error "No valid same-domain register setup path"
  }
  return $minimum
}
