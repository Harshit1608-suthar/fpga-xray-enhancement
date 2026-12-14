# run_hls.tcl -- drive Vitis HLS from the command line.
#
#     cd hls
#     vitis_hls -f run_hls.tcl
#
# WHY BOTHER WITH A SCRIPT INSTEAD OF THE GUI
# -----------------------------------------------------------------------------
# Three reasons, and the third is the one that matters for this project.
#
# 1. It is repeatable. Clicking through the GUI, you will eventually forget to
#    set the part number or the clock, get a report that says 7 ns when the
#    board runs at 10, and draw the wrong conclusion.
#
# 2. It is fast to redo. Change one pragma, re-run one command, compare.
#
# 3. NONE OF THIS NEEDS THE BOARD. Vitis HLS runs entirely on your laptop. C
#    simulation, C synthesis, the latency estimate, the LUT/BRAM/DSP numbers,
#    even the exported IP -- all of it is software. You only need the PYNQ in
#    the lab for the very last step, actually running the bitstream. So get the
#    whole flow working at home and walk into the lab with a finished .bit file.
#
# WHAT EACH STEP COSTS, ROUGHLY, ON A LAPTOP
#     csim        seconds          does it compute the right pixels
#     csynth      2-10 minutes     how fast and how big
#     cosim       20-60 minutes    do the pragmas actually work (see note)
#     export      2-5 minutes      produces the IP for Vivado
#
# DO NOT SKIP COSIM. C simulation ignores every pragma, so it cannot catch a
# wrong ARRAY_PARTITION or a dependence you lied about. Co-simulation runs the
# generated RTL against the same testbench and is the only step that proves the
# hardware, specifically, is right. It is slow because it simulates every clock
# cycle of 262,144 pixels -- start it and go and do something else.

# ---------------------------------------------------------------- settings
set PROJ    "vitis_xray"
set SOLN    "solution1"

# PYNQ-Z2. The speed grade (-1) is part of the part number and it changes the
# timing report, so get it right.
set PART    "xc7z020clg400-1"

# 10 ns = 100 MHz. The Zynq PS gives you 100 MHz on FCLK_CLK0 by default, so
# this is the honest number to design against. If synthesis reports a negative
# slack, SLOW THE CLOCK DOWN rather than fighting it -- a 50 MHz design that
# works beats a 150 MHz design that does not meet timing in Vivado.
set PERIOD   10

# Absolute path to the golden images, worked out from wherever you launched
# this. The testbench needs it because C simulation does not run from this
# directory -- Vitis runs it from deep inside the solution folder.
set GOLDEN  [file normalize "../results/golden_1024"]

# ---------------------------------------------------------------- project
open_project -reset $PROJ

add_files xray_enhance.cpp
add_files -tb tb_xray_enhance.cpp

set_top xray_enhance

open_solution -reset $SOLN
set_part $PART
create_clock -period $PERIOD -name default

puts "=========================================================="
puts " part   : $PART"
puts " clock  : $PERIOD ns  ([expr {1000.0 / $PERIOD}] MHz)"
puts " golden : $GOLDEN"
puts "=========================================================="

# ---------------------------------------------------------------- 1. C sim
# Does it compute the right pixels? If this fails, nothing else is worth doing.
csim_design -argv "$GOLDEN"

# ------------------------------------------------------------ 2. C synthesis
# How fast and how big. Afterwards read:
#   $PROJ/$SOLN/syn/report/xray_enhance_csynth.rpt
# and look for two things:
#   - "Interval" in the Performance Estimates -- total cycles per frame.
#     Divide by 100,000,000 to get seconds. Put the cycle count into
#     results/fpga_results.json as timing.latency_cycles.
#   - the Utilization Estimates table -- BRAM_18K, DSP48E, FF, LUT. Those four
#     numbers go into the resources block of the same JSON file.
csynth_design

# --------------------------------------------------------- 3. co-simulation
# The only step that tests the actual hardware. Commented out because it takes
# tens of minutes; uncomment it once csynth looks sane, then go and have lunch.
#
# If csim passes and cosim fails, the bug is in a pragma, not in your
# arithmetic. That is a short list to check: ARRAY_PARTITION on an array you
# then index dynamically, a DEPENDENCE you promised and did not keep, or a
# PIPELINE on a loop whose trip count is not actually fixed.
#
# cosim_design -argv "$GOLDEN" -trace_level none

# ------------------------------------------------------------- 4. export IP
# Produces the IP that Vivado needs to build a bitstream. Uncomment when the
# three steps above are all clean.
#
export_design -format ip_catalog -display_name "X-ray Enhance v3 1024" -vendor pec -version 1.0

puts ""
puts "=========================================================="
puts " done. read the reports in:"
puts "   $PROJ/$SOLN/syn/report/"
puts ""
puts " then copy the numbers into results/fpga_results.json so the"
puts " dashboard's FPGA tab lights up."
puts "=========================================================="

exit
