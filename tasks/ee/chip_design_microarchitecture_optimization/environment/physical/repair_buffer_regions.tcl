# Assign physical repeaters by connectivity. Original synthesized router
# cells stay fenced; new buffer/inverter chains spanning routers may occupy
# the fixed link corridor/core. They remain included in postroute cell area.
namespace eval task_noc_repair {
  variable buffers
  variable memo
  variable visiting

  proc property_true {inst name} {
    set property [odb::dbBoolProperty_find $inst $name]
    return [expr {$property ne "NULL" && [$property getValue]}]
  }
  proc set_link_property {inst value} {
    set property [odb::dbBoolProperty_find $inst task_noc_link_repeater]
    if {$property eq "NULL"} {
      odb::dbBoolProperty_create $inst task_noc_link_repeater $value
    } else {
      $property setValue $value
    }
  }
  proc owner {name external} {
    if {$external} {
      if {[regexp {_([01])_[io](\[[0-9]+\])?$} $name _ index]} {
        return [expr {1 << $index}]
      }
    } elseif {[regexp {^i_floo_nw_router([01])/} $name _ index]} {
      return [expr {1 << $index}]
    }
    return 0
  }
  proc endpoints {net direction} {
    variable buffers
    variable memo
    variable visiting
    if {$net eq "NULL"} {return 0}
    set key [list $net $direction]
    if {[dict exists $memo $key]} {return [dict get $memo $key]}
    if {[dict exists $visiting $key]} {error "Transparent repair-buffer cycle"}
    dict set visiting $key 1
    if {$direction eq "upstream"} {
      set endpoint OUTPUT
      set opposite INPUT
    } else {
      set endpoint INPUT
      set opposite OUTPUT
    }
    set result 0
    foreach term [$net getITerms] {
      if {[$term getIoType] ne $endpoint} {continue}
      set inst [$term getInst]
      if {[dict exists $buffers $inst]} {
        foreach arc [$inst getITerms] {
          if {[$arc getIoType] eq $opposite} {
            set result [expr {$result | [endpoints [$arc getNet] $direction]}]
          }
        }
      } else {
        set result [expr {$result | [owner [$inst getName] 0]}]
      }
    }
    foreach term [$net getBTerms] {
      if {[$term getIoType] eq $opposite} {
        set result [expr {$result | [owner [$term getName] 1]}]
      }
    }
    dict unset visiting $key
    dict set memo $key $result
    return $result
  }
  proc assign {} {
    variable buffers [dict create]
    variable memo [dict create]
    variable visiting [dict create]
    set block [ord::get_db_block]
    foreach inst [$block getInsts] {
      if {![property_true $inst task_noc_original_router_logic]
          && [regexp {^(BUF|INV).*_ASAP7_75t_R$} [[$inst getMaster] getName]]} {
        dict set buffers $inst 1
      }
    }
    set cross_count 0
    set released 0
    set returned 0
    dict for {inst ignored} $buffers {
      set upstream 0
      set downstream 0
      foreach term [$inst getITerms] {
        if {[$term getIoType] eq "INPUT"} {
          set upstream [expr {$upstream | [endpoints [$term getNet] upstream]}]
        } elseif {[$term getIoType] eq "OUTPUT"} {
          set downstream [expr {$downstream | [endpoints [$term getNet] downstream]}]
        }
      }
      set cross [expr {($upstream == 1 && ($downstream & 2))
                      || ($upstream == 2 && ($downstream & 1))}]
      set group [$inst getGroup]
      if {$cross} {
        incr cross_count
        if {$group ne "NULL"} {
          $group removeInst $inst
          incr released
        }
        set_link_property $inst 1
      } elseif {[property_true $inst task_noc_link_repeater]} {
        set_link_property $inst 0
        # If optimization makes an old link repeater local, return it to
        # the single owning router (or its unchanged hierarchy's router).
        set mask [expr {$upstream | $downstream}]
        if {$mask ni {1 2}} {set mask [owner [$inst getName] 0]}
        if {$mask in {1 2}} {
          set index [expr {$mask == 1 ? 0 : 1}]
          set target [$block findGroup "task_router${index}"]
          if {$target eq "NULL"} {error "Missing fixed router group"}
          $target addInst $inst
          incr returned
        }
      }
    }
    puts "TASK_LINK_REPEATERS cross_router=$cross_count released=$released returned_local=$returned"
  }
}
task_noc_repair::assign
