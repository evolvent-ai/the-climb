source [file join [file dirname [info script]] refresh_regions.tcl]
# The original global pass placed newly created buffers before membership was
# restored. Refine the complete placement with the corrected fixed regions.
global_placement -incremental -density $::env(PLACE_DENSITY) \
  -pad_left $::env(CELL_PAD_IN_SITES_GLOBAL_PLACEMENT) \
  -pad_right $::env(CELL_PAD_IN_SITES_GLOBAL_PLACEMENT)
estimate_parasitics -placement
