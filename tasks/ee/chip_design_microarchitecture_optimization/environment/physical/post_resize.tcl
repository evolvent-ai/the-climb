# Repair buffers must be owned by the same fixed router region as their logic.
# Refine their placement before legalization; keep the public region boxes.
source [file join [file dirname [info script]] refresh_regions.tcl]
global_placement -incremental -density 0.70 \
  -pad_left $::env(CELL_PAD_IN_SITES_GLOBAL_PLACEMENT) \
  -pad_right $::env(CELL_PAD_IN_SITES_GLOBAL_PLACEMENT)
estimate_parasitics -placement
