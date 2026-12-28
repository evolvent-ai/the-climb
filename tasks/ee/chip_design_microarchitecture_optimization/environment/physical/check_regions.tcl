# Check the actual cells after placement and routing; never infer distance from die width.
set block [ord::get_db_block]
set units [$block getDbUnitsPerMicron]
foreach index {0 1} box {{5 5 185 315} {935 5 1115 315}} {
  lassign $box lx ly ux uy
  set count 0
  set failures 0
  set group [$block findGroup "task_router${index}"]
  if {$group eq "NULL"} {error "Missing fixed router region $index"}
  foreach inst [$block getInsts] {
    set link_property [odb::dbBoolProperty_find $inst task_noc_link_repeater]
    if {$link_property ne "NULL" && [$link_property getValue]} {
      set original [odb::dbBoolProperty_find $inst task_noc_original_router_logic]
      if {($original ne "NULL" && [$original getValue])
          || ![regexp {^(BUF|INV).*_ASAP7_75t_R$} [[$inst getMaster] getName]]
          || [$inst getGroup] ne "NULL"} {
        error "Invalid link-repeater exception: [$inst getName]"
      }
      continue
    }
    if { ![string match "i_floo_nw_router${index}/*" [$inst getName]]
         && [$inst getGroup] ne $group } { continue }
    incr count
    set bounds [$inst getBBox]
    if { [$bounds xMin] < round($lx * $units) || [$bounds yMin] < round($ly * $units)
         || [$bounds xMax] > round($ux * $units) || [$bounds yMax] > round($uy * $units) } {
      incr failures
    }
  }
  puts "TASK_REGION_CHECK router=$index instances=$count violations=$failures gap_um=750"
  if { $count == 0 || $failures != 0 } { error "Router $index violated the fixed physical boundary" }
}
