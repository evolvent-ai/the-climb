# Use the exact original implementations, including log verdict interpretation.
source $::env(SCRIPTS_DIR)/util.tcl
source $::env(SCRIPTS_DIR)/formal_check.tcl
run_lec_test 6_final 1_synth_lec.v 6_final_lec.v
