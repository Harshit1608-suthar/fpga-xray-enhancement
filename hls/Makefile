# Makefile -- build and run the HLS testbench on your own laptop.
#
#     make test     compile and run the bit-exactness check
#     make clean    delete the binary
#
# You do NOT need Vitis or the board for this. It is plain C++ and it is the
# fastest feedback loop you have: a few seconds per run, versus minutes for
# Vitis C simulation and tens of minutes for synthesis.
#
# -O2 so the naive reference (which blurs a 512x512 image with a 25-tap loop
# twice) finishes quickly. -Wall -Wextra because a warning here is usually a
# real bug in integer code.
#
# The two -Wno- flags switch off the only two warnings this code SHOULD produce
# on a normal compiler, both of them about Vitis HLS directives that g++ has no
# reason to understand:
#
#   unknown-pragmas  every `#pragma HLS ...` line. g++ ignoring them is exactly
#                    why the same file runs here and synthesises there.
#   unused-label     the loop names (ROW:, COL:, MAP_ROW: ...). They do nothing
#                    in C++; they exist so the Vitis synthesis and schedule
#                    reports say "COUNT_COL has II=2" instead of
#                    "loop 3 in region 2 has II=2". Worth keeping.
#
# They are silenced rather than left on so that a REAL warning stands out
# instead of scrolling past in a wall of forty lines of noise. If you ever see
# any other warning from this build, read it -- in integer code it is usually a
# truncation or a sign problem, which is precisely what breaks bit-exactness.

CXX      ?= g++
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++11 -Wno-unknown-pragmas -Wno-unused-label
GOLDEN   ?= ../results/golden_1024

all: tb_xray

tb_xray: tb_xray_enhance.cpp xray_enhance.cpp xray_enhance.h xray_config.h
	$(CXX) $(CXXFLAGS) -o $@ tb_xray_enhance.cpp xray_enhance.cpp

test: tb_xray
	./tb_xray $(GOLDEN)

# make asan -- the same test with bounds checking switched on.
#
# WHY YOU WANT THIS. Reading past the end of a line buffer is the one mistake
# that C simulation handles WORSE than hardware does. On your laptop it reads
# whatever happens to sit in the next few bytes of memory, so you get a wrong
# image, or a crash, or -- worst of all -- the correct answer today and a wrong
# one tomorrow. In hardware the same index wraps around inside a BRAM and reads
# a real pixel from somewhere else entirely, silently, forever.
#
# AddressSanitizer catches it and tells you the file, the line and the name of
# the array. Costs about 2x run time, so it is not the default, but run it
# whenever you change anything about indexing, borders, or buffer sizes.
asan: tb_xray_enhance.cpp xray_enhance.cpp xray_enhance.h xray_config.h
	$(CXX) -O1 -g -std=c++11 -Wno-unknown-pragmas -Wno-unused-label \
	       -fsanitize=address,undefined \
	       -o tb_xray_asan tb_xray_enhance.cpp xray_enhance.cpp
	./tb_xray_asan $(GOLDEN)

# Regenerate xray_config.h from config.py, then rebuild. Run this after any
# change to config.py -- or just run it every time, it is instant.
header:
	cd .. && python export_hls_header.py

clean:
	rm -f tb_xray tb_xray_asan

.PHONY: all test asan header clean
