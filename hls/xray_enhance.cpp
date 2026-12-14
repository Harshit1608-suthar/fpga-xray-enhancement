/*
 * xray_enhance.cpp
 * ----------------
 * The three stages as hardware. Every number comes from xray_config.h, which
 * is generated from config.py -- there are no magic constants in this file,
 * on purpose.
 *
 * HOW TO READ THIS FILE
 * ---------------------------------------------------------------------------
 * Three functions, in pipeline order, then the top function that chains them.
 *
 * The thing that will look strange if you have only written software before is
 * the "line buffer". In software you blur a pixel by reading its 24 neighbours
 * straight out of the image array. In hardware you cannot: external memory
 * gives you roughly one value per cycle, so 25 random reads per pixel means 25
 * cycles per pixel, and a 512x512 frame would take 6.5 million cycles.
 *
 * The fix is to stop re-reading. A 5x5 window only ever needs five rows at
 * once, so keep five rows inside the chip and stream each input pixel in
 * exactly once. The window then slides sideways through those rows for free.
 * One read per pixel instead of 25.
 *
 * THE PRAGMAS
 * ---------------------------------------------------------------------------
 * Lines starting `#pragma HLS` are instructions to Vitis HLS. A normal C++
 * compiler ignores them, which is why this exact file both runs on your laptop
 * and synthesises on the board. They do not change the arithmetic -- they only
 * change how much hardware gets built and how fast it runs. If you delete them
 * all, the design still produces identical pixels, just slowly.
 *
 *   PIPELINE II=1      start a new pixel every clock cycle
 *   ARRAY_PARTITION    split an array into separate memories so several
 *                      elements can be read in the same cycle
 *   INTERFACE m_axi    this pointer is a real address in the board's DDR
 *   INTERFACE s_axilite  the CPU sets this up over a control register
 */

#include "xray_enhance.h"

/* ===========================================================================
 * STAGES 1 AND 3 -- the 5x5 blur, shared
 * ===========================================================================
 *
 * Stage 1 writes out the blurred pixel. Stage 3 wants the blurred pixel AND
 * the original, to subtract one from the other. Those differ by one line, so
 * they are ONE function with a flag rather than two near-identical copies.
 *
 * That is not just tidiness. Written as one function called twice, Vitis HLS
 * can build the filter hardware once and reuse it for both passes. Written as
 * two functions it builds two, which means two sets of line buffers and two
 * sets of multipliers for no benefit. Check your utilisation report: if the
 * Gaussian appears twice, you have lost about 1,500 LUTs for nothing.
 *
 * (If HLS does not share them automatically, add
 *      #pragma HLS ALLOCATION function instances=blur_pass limit=1
 *  to xray_enhance below.)
 */
static void blur_pass(const pixel_t *src, pixel_t *dst, int sharpen)
{
    /* ---------------------------------------------------------------- memory
     * Six rows of the image, held inside the chip.
     *
     * Why six and not five? Five rows are being read by the window right now.
     * While that happens we are already fetching the row we will need next, and
     * it has to go somewhere that is not one of those five. Hence a sixth.
     *
     * 6 * 512 bytes = 3 KB. On the PYNQ-Z2 that is about two BRAM blocks out
     * of 280, so this is cheap. ARRAY_PARTITION ... dim=1 turns the one array
     * into six independent memories, which is what lets all five rows be read
     * in the same cycle. Without it they share one memory with two ports and
     * the loop cannot reach one pixel per cycle. */
    pixel_t lb[LB_ROWS][IMG_SIZE];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1

    /* The 5x5 window itself. Partitioned completely, so it becomes 25 flip-flop
     * registers rather than a memory -- all 25 values are needed at once. */
    pixel_t win[KERNEL_SIZE][KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=win complete dim=0

    /* ------------------------------------------------------------- preload
     * Before the first output row we need input rows -2, -1, 0, 1, 2. There is
     * no row -2, so "replicate the edge" means rows 0, 0, 0, 1, 2. This is the
     * C++ version of numpy's np.pad(..., mode="edge"), and it is the same thing
     * OpenCV calls BORDER_REPLICATE. The two must agree or every border pixel
     * comes out different. */
PRELOAD_ROW:
    for (int k = 0; k < KERNEL_SIZE; k++) {
        const int r = clamp_coord(k - KERNEL_RADIUS);
    PRELOAD_COL:
        for (int x = 0; x < IMG_SIZE; x++) {
#pragma HLS PIPELINE II=1
            lb[k][x] = src[r * IMG_SIZE + x];
        }
    }

    /* `base` is the rotation of the buffer. Slot (base + k) % LB_ROWS holds
     * input row clamp(y - 2 + k). Rotating a pointer is free; copying 512
     * bytes up by one row every line would not be. */
    int base = 0;

ROW:
    for (int y = 0; y < IMG_SIZE; y++) {
        /* Which physical slot holds each of the five rows this output row
         * needs. base + k is at most 10, so the wrap is one subtraction and
         * not a real division. */
        int s[KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=s complete dim=0
        for (int k = 0; k < KERNEL_SIZE; k++) {
            int t = base + k;
            if (t >= LB_ROWS) t -= LB_ROWS;
            s[k] = t;
        }

        /* The spare slot, where we stash the row needed by the NEXT output
         * row (its bottom tap, input row y+3, clamped at the last row). */
        int wslot = base + KERNEL_SIZE;
        if (wslot >= LB_ROWS) wslot -= LB_ROWS;
        const int next_row = clamp_coord(y + 1 + KERNEL_RADIUS);

        /* ------------------------------------------------- prime the window
         * Same replicate rule, now sideways. At x = 0 the window needs columns
         * -2, -1, 0, 1, 2, i.e. columns 0, 0, 0, 1, 2. Filling all five window
         * positions with column 0 first, then streaming in columns 1 and 2,
         * produces exactly that. */
        for (int k = 0; k < KERNEL_SIZE; k++) {
            const pixel_t v = lb[s[k]][0];
            for (int j = 0; j < KERNEL_SIZE; j++) win[k][j] = v;
        }
        lb[wslot][0] = src[next_row * IMG_SIZE];

        /* ------------------------------------------------------- the hot loop
         * Runs two iterations past the end of the row. Those two do no output;
         * they exist to push the last real column into the middle of the
         * window, because the window reports pixel x only once column x+2 has
         * arrived. The jargon for this is "pipeline flush"; the cost is
         * 2 cycles out of 514 per row. */
    COL:
        for (int xx = 1; xx < IMG_SIZE + KERNEL_RADIUS; xx++) {
#pragma HLS PIPELINE II=1
            /* Past the right-hand edge, keep re-reading the last column --
             * replicate again. */
            const int c = (xx < IMG_SIZE) ? xx : (IMG_SIZE - 1);

            /* Slide the window one step left and drop in the new column. */
            for (int k = 0; k < KERNEL_SIZE; k++) {
                for (int j = 0; j < KERNEL_SIZE - 1; j++) win[k][j] = win[k][j + 1];
                win[k][KERNEL_SIZE - 1] = lb[s[k]][c];
            }

            /* One pixel of the next row fetched per cycle, overlapped with the
             * work above. This is why the row load costs nothing. */
            if (xx < IMG_SIZE) lb[wslot][xx] = src[next_row * IMG_SIZE + xx];

            const int x = xx - KERNEL_RADIUS;
            if (x >= 0) {
                /* ------------------------------------------ the 25-tap sum
                 * No DSP blocks are used here even though it reads like 25
                 * multiplications. The weights are 1, 4, 6, 16, 24 and 36:
                 * HLS turns x*4 into x<<2, x*6 into (x<<2)+(x<<1), and so on.
                 * Expect 0 DSPs and a few hundred LUTs for this adder tree.
                 *
                 * DO NOT "optimise" this into two 1x5 passes. A separable
                 * Gaussian is mathematically equal only in exact arithmetic.
                 * Splitting it means rounding twice instead of once, the
                 * results differ by a gray level here and there, and you lose
                 * bit-exactness against the Python reference. Save the LUTs
                 * somewhere it does not cost you your correctness proof. */
                int acc = 0;
                for (int ky = 0; ky < KERNEL_SIZE; ky++)
                    for (int kx = 0; kx < KERNEL_SIZE; kx++)
                        acc += (int)win[ky][kx] * GAUSS_KERNEL[ky][kx];

                const pixel_t blurred = gauss_round(acc);

                if (sharpen) {
                    /* The centre of the window IS the original pixel (y, x),
                     * already perfectly aligned with its own blur. That is the
                     * neat part of doing stage 3 this way: no delay line is
                     * needed to line the two up, because the data the blur
                     * consumed is still sitting in the register that produced
                     * it. */
                    const int orig = (int)win[KERNEL_RADIUS][KERNEL_RADIUS];
                    const int detail = orig - (int)blurred;
                    dst[y * IMG_SIZE + x] =
                        clip_pixel(orig + unsharp_boost(detail));
                } else {
                    dst[y * IMG_SIZE + x] = blurred;
                }
            }
        }

        base++;
        if (base >= LB_ROWS) base = 0;
    }
}

void xray_gaussian(const pixel_t *src, pixel_t *dst)
{
    blur_pass(src, dst, 0);
}

void xray_unsharp(const pixel_t *src, pixel_t *dst)
{
    blur_pass(src, dst, 1);
}

/* ===========================================================================
 * STAGE 2 -- CLAHE
 * ===========================================================================
 *
 * This is the stage that will give you trouble, so here is the shape of it
 * before the code.
 *
 * The image is cut into a 4x4 grid of 128x128 tiles. For each tile we count
 * how many pixels have each gray level (a histogram), flatten that count into
 * a brightness mapping curve, and then apply the curve. Doing it per tile is
 * what makes it "adaptive" -- a dark lung field gets its own curve, separate
 * from the bright spine.
 *
 * Two problems, both solved below.
 *
 * PROBLEM 1: you cannot do it in one pass.
 *   The curve for a tile depends on every pixel in that tile, so pixel (0,0)
 *   cannot be output until pixel (127,127) has been seen. So the image is read
 *   twice: once to count, once to map. That is why this design uses DDR
 *   buffers instead of a pure stream.
 *
 * PROBLEM 2: tile boundaries would show as a visible grid.
 *   If every pixel simply used its own tile's curve, you would see hard seams
 *   where the curve changes. So each output pixel mixes the curves of its four
 *   nearest tile centres, weighted by how close it is to each. That mixing is
 *   the bilinear blend at the bottom, and it is where the fixed-point tricks
 *   live.
 *
 * WHAT WAS DELIBERATELY NOT COPIED FROM OPENCV
 *   OpenCV redistributes the clipped excess in a while-loop that runs until no
 *   bin is over the limit. A loop whose trip count is unknown cannot be
 *   pipelined in HLS, so the reference does exactly ONE redistribution pass
 *   and accepts that around 32 of 256 bins end up slightly over the limit.
 *   This C++ does the same single pass. If a professor asks why your CLAHE is
 *   not identical to OpenCV's, that is the answer, and it is a design decision
 *   rather than a bug.
 */

/* Build one tile's 256-entry curve. Called 16 times per frame. */
static void build_lut(const hist_t hist_in[CLAHE_BINS], pixel_t lut[CLAHE_BINS])
{
    int hist[CLAHE_BINS];

    /* ---- 1. clip the tall bins and total up what was taken away.
     * Clipping is the "CL" in CLAHE -- contrast LIMITED. Without it, a flat
     * region with almost no real detail gets its tiny variations stretched to
     * full scale, and you amplify sensor noise into something that looks like
     * anatomy. On a medical image that is the worst possible failure. */
    int excess = 0;
CLIP:
    for (int b = 0; b < CLAHE_BINS; b++) {
#pragma HLS PIPELINE II=1
        const int h = (int)hist_in[b];
        if (h > CLAHE_CLIP_HEIGHT) {
            excess += h - CLAHE_CLIP_HEIGHT;
            hist[b] = CLAHE_CLIP_HEIGHT;
        } else {
            hist[b] = h;
        }
    }

    /* ---- 2. hand the confiscated counts back out.
     * Both of these are divisions by 256, which is a power of two, and excess
     * is never negative -- so >> and & are exactly equal to / and %, with no
     * divider hardware. */
    const int bonus     = excess >> CLAHE_BIN_SHIFT;   /* excess / 256 */
    const int remainder = excess & CLAHE_BIN_MASK;     /* excess % 256 */

SPREAD:
    for (int b = 0; b < CLAHE_BINS; b++) {
#pragma HLS PIPELINE II=1
        hist[b] += bonus;
    }

    /* The leftover counts (fewer than 256 of them) go in one at a time, spread
     * evenly across the gray range with a constant stride.
     *
     * The obvious alternative -- dump them into bins 0, 1, 2, ... -- is what
     * most textbook implementations do, and it is wrong for a chest X-ray: the
     * darkest bins are the air background, already the most populated, so the
     * bias lands exactly where it does the most damage. A stride is symmetric,
     * and the walk itself is one counter -- but see the next paragraph for the
     * part that is not free.
     *
     * `CLAHE_BINS / remainder` is the one division in this file. It is safe:
     * both sides are positive, so C's truncation and Python's floor agree.
     * It runs 16 times per frame (once per tile), not per pixel, so an HLS
     * divider here costs almost nothing. If you want it gone, replace it with
     * a 256-entry constant ROM holding 256/r for every r.
     *
     * stride * remainder <= 256 always, so index i * stride never exceeds 255
     * and no bin is hit twice. The mask is kept anyway because the Python
     * reference has it, and the two must stay line-for-line comparable. */
    if (remainder) {
        const int stride = CLAHE_BINS / remainder;
    REMAINDER:
        for (int i = 0; i < CLAHE_BINS; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=255 avg=100
            if (i >= remainder) break;
            hist[(i * stride) & CLAHE_BIN_MASK] += 1;
        }
    }

    /* ---- 3. integrate into a running total, and scale it to 0..255.
     *
     * The running total always finishes at exactly 128*128 = 16384, because
     * clipping removed `excess` counts and step 2 put back exactly `excess`.
     * 16384 is 2^14, so dividing by it is a shift by 14 -- no divider. The
     * Python test suite asserts that total, which is what makes this shift
     * safe to hard-code. */
    int cdf = 0;
CDF:
    for (int b = 0; b < CLAHE_BINS; b++) {
#pragma HLS PIPELINE II=1
        cdf += hist[b];
        lut[b] = (pixel_t)((cdf * MAX_VAL) >> CLAHE_CDF_SHIFT);
    }
}

void xray_clahe(const pixel_t *src, pixel_t *dst)
{
    /* 16 histograms of 256 bins. A bin must be able to hold a whole tile:
     * 16384 pixels at 512x512 (16 bits is enough, 8 KB), but 65536 at
     * 1024x1024, one more than 16 bits can count -- so hist_t, from the
     * generated header, is 32 bits there (16 KB). A uniform tile would
     * otherwise wrap its bin back to zero; section 6 of the testbench checks
     * exactly that case.
     *
     * Deliberately NOT partitioned. The counting loop touches exactly one bin
     * per pixel, so one memory port is all it needs, and splitting it into 16
     * memories would only add a 16-way mux on every access. Partition arrays
     * when you need several values in the SAME cycle -- not by reflex. */
    static hist_t hist[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS];

    /* The curves, though, DO need partitioning: the mapping loop reads four of
     * them at once, from four different tiles. Completely splitting both tile
     * dimensions gives 16 independent 256-byte memories, so four reads in one
     * cycle is possible. 4 KB total, probably built from LUTRAM. */
    static pixel_t lut[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS];
#pragma HLS ARRAY_PARTITION variable=lut complete dim=1
#pragma HLS ARRAY_PARTITION variable=lut complete dim=2

ZERO_TY:
    for (int ty = 0; ty < CLAHE_TILES; ty++)
    ZERO_TX:
        for (int tx = 0; tx < CLAHE_TILES; tx++)
        ZERO_B:
            for (int b = 0; b < CLAHE_BINS; b++) {
#pragma HLS PIPELINE II=1
                hist[ty][tx][b] = 0;
            }

    /* ---------------------------------------------------- pass 1: count
     * One read per pixel, one histogram bump per pixel.
     *
     * HLS WILL PROBABLY NOT PIPELINE THIS AT ONE PIXEL PER CYCLE, and the
     * reason is worth understanding because it comes up constantly. Reading a
     * memory takes a cycle or two. If two consecutive pixels have the same
     * gray level in the same tile, the second one would read the bin before
     * the first one's increment has landed, and the count would come out
     * wrong. HLS spots that and refuses to overlap the iterations, so you get
     * II=2 or 3 and a warning in the log.
     *
     * The forwarding register below fixes the common case: remember the
     * address and the value just written, and if the next pixel wants the same
     * address, use the remembered value instead of re-reading stale memory.
     * This is the standard histogram trick and it belongs in your report.
     *
     * WHAT NOT TO DO. Every forum answer about this says to add
     *
     *     #pragma HLS DEPENDENCE variable=hist inter false
     *
     * which tells HLS "trust me, two iterations never touch the same bin".
     * That is simply false for a histogram, and it is a trap, because C
     * SIMULATION IGNORES PRAGMAS. The C testbench would still pass. You would
     * only discover the corrupted counts in C/RTL co-simulation, or worse, on
     * the board with a deadline approaching. One forwarding register covers a
     * distance of one iteration; if the memory read latency is two cycles, the
     * pragma lets a distance-two collision through and the histogram is quietly
     * wrong.
     *
     * So: no DEPENDENCE pragma here. Let HLS pick a safe II. If you want the
     * speed, earn it honestly with
     *
     *     #pragma HLS BIND_STORAGE variable=hist type=ram_2p impl=lutram
     *
     * which drops the read latency to one cycle so a single forwarding register
     * really is enough. Even at II=2 this pass is about 524,000 cycles, roughly
     * 5 ms at 100 MHz. Slower than you want, correct for certain. Get the
     * numbers on the board first, optimise after. */
    int prev_addr = -1;
    hist_t prev_val = 0;

COUNT_ROW:
    for (int y = 0; y < IMG_SIZE; y++) {
        const int ty = y >> CLAHE_TILE_SHIFT;        /* y / 128 */
    COUNT_COL:
        for (int x = 0; x < IMG_SIZE; x++) {
#pragma HLS PIPELINE II=1
            const int tx = x >> CLAHE_TILE_SHIFT;
            const int v  = (int)src[y * IMG_SIZE + x];

            /* A single number identifying this exact bin, used only to spot a
             * repeat of the previous pixel. */
            const int addr = ((ty * CLAHE_TILES + tx) << CLAHE_BIN_SHIFT) + v;
            const hist_t cur =
                (addr == prev_addr) ? prev_val : hist[ty][tx][v];
            const hist_t nxt = (hist_t)(cur + 1);

            hist[ty][tx][v] = nxt;
            prev_addr = addr;
            prev_val  = nxt;
        }
    }

    /* ------------------------------------------------- build the 16 curves */
LUT_TY:
    for (int ty = 0; ty < CLAHE_TILES; ty++)
    LUT_TX:
        for (int tx = 0; tx < CLAHE_TILES; tx++)
            build_lut(hist[ty][tx], lut[ty][tx]);

    /* ---------------------------------------------------- pass 2: remap
     *
     * THE FIXED-POINT BLEND, which is the clever bit of the whole project.
     *
     * Tile 0's centre sits at pixel 64, tile 1's at 192, and so on -- centre
     * of tile t is 128*t + 64. Measure a column from the first centre:
     *
     *     xi = x - 64
     *
     * Because the tile size is 128 = 2^7, splitting xi into "which pair of
     * tiles" and "how far between them" is not arithmetic at all, it is just
     * reading different bits of the same number:
     *
     *     tx0 = xi >> 7      the upper bits  -> the tile index
     *     wx  = xi & 127     the lower bits  -> the distance, already over 128
     *
     * So the blend weight is an exact fraction with denominator 128. This is
     * not an approximation of a floating-point blend; the float version's
     * weights were multiples of 1/128 anyway. Same numbers, no float, no DSP.
     *
     * xi is negative in the left-hand half tile (x = 0 gives -64), and that is
     * the one place the shift must floor rather than truncate: -64 >> 7 is -1,
     * which then clamps to tile 0. Clamping both indices is what makes the
     * outer half tile on each edge fall back to a single curve.
     *
     * Four reads and three multiply-adds per pixel, one pixel per cycle. The
     * multiplies are by values under 128, so HLS may use a DSP or two here --
     * that is fine, you have 220. */
MAP_ROW:
    for (int y = 0; y < IMG_SIZE; y++) {
        const int yi  = y - TILE_CENTER;
        const int wy  = yi & CLAHE_W_MASK;
        const int ty0 = clamp_tile(yi >> CLAHE_TILE_SHIFT);
        const int ty1 = clamp_tile((yi >> CLAHE_TILE_SHIFT) + 1);

    MAP_COL:
        for (int x = 0; x < IMG_SIZE; x++) {
#pragma HLS PIPELINE II=1
            const int xi  = x - TILE_CENTER;
            const int wx  = xi & CLAHE_W_MASK;
            const int tx0 = clamp_tile(xi >> CLAHE_TILE_SHIFT);
            const int tx1 = clamp_tile((xi >> CLAHE_TILE_SHIFT) + 1);

            const int v = (int)src[y * IMG_SIZE + x];

            const int a = (int)lut[ty0][tx0][v];      /* top-left     */
            const int b = (int)lut[ty0][tx1][v];      /* top-right    */
            const int c = (int)lut[ty1][tx0][v];      /* bottom-left  */
            const int d = (int)lut[ty1][tx1][v];      /* bottom-right */

            const int top = a * (CLAHE_W_ONE - wx) + b * wx;   /* <= 32640   */
            const int bot = c * (CLAHE_W_ONE - wx) + d * wx;
            const int num = top * (CLAHE_W_ONE - wy) + bot * wy; /* <= 255*W*W: 22 bits at 512, 24 at 1024 */

            /* 4,177,920 needs 22 bits. An int16_t accumulator here wraps
             * around and you get bright blotches where the image should be
             * smooth -- a spectacular-looking bug with a one-word cause. */
            dst[y * IMG_SIZE + x] = blend_round(num);
        }
    }
}

/* ===========================================================================
 * TOP FUNCTION
 * ===========================================================================
 *
 * Buffer use, in order:
 *
 *     stage 1   src     -> dst         dst now holds the denoised image
 *     stage 2   dst     -> scratch     scratch holds the contrast-enhanced one
 *     stage 3   scratch -> dst         dst holds the finished image
 *
 * Two 256 KB buffers in DDR plus the read-only input. The input is never
 * written, so a host can push one image and run the accelerator repeatedly
 * with different settings without re-uploading it.
 *
 * THE INTERFACE PRAGMAS
 * ---------------------------------------------------------------------------
 * m_axi means "this pointer is a real DDR address and the accelerator fetches
 * from it itself", which is the simplest thing to drive from PYNQ: allocate a
 * buffer, write its physical address into a register, start the block.
 *
 * `depth=` only matters for C/RTL co-simulation -- it tells the simulator how
 * big the buffer is. It has no effect on the hardware.
 *
 * On the PYNQ side this becomes roughly:
 *
 *     from pynq import Overlay, allocate
 *     ol  = Overlay("xray.bit")
 *     ip  = ol.xray_enhance_0
 *     src = allocate(shape=(512, 512), dtype=np.uint8)
 *     mid = allocate(shape=(512, 512), dtype=np.uint8)
 *     dst = allocate(shape=(512, 512), dtype=np.uint8)
 *     src[:] = image
 *     src.flush()
 *     ip.write(0x10, src.physical_address)     # offsets come from the
 *     ip.write(0x1c, mid.physical_address)     # driver header Vitis HLS
 *     ip.write(0x28, dst.physical_address)     # generates -- do not guess
 *     ip.write(0x00, 1)                        # ap_start
 *     while not (ip.read(0x00) & 2): pass      # wait for ap_done
 *     dst.invalidate()
 *
 * Read the real register offsets out of the generated xray_enhance_hw.h.
 * Guessing them is the single most common way to get an accelerator that
 * runs and returns garbage.
 */
#if !defined(XRAY_V2) && !defined(XRAY_V3)
/* ---------------------------------------------------------------- v1 top
 * Four passes over DDR: blur (src -> dst), CLAHE count (dst), CLAHE map
 * (dst -> scratch), unsharp (scratch -> dst). */
void xray_enhance(const pixel_t *src, pixel_t *scratch, pixel_t *dst)
{
#pragma HLS INTERFACE m_axi port=src     offset=slave bundle=gmem0 depth=1048576
#pragma HLS INTERFACE m_axi port=scratch offset=slave bundle=gmem1 depth=1048576
#pragma HLS INTERFACE m_axi port=dst     offset=slave bundle=gmem2 depth=1048576
#pragma HLS INTERFACE s_axilite port=src     bundle=control
#pragma HLS INTERFACE s_axilite port=scratch bundle=control
#pragma HLS INTERFACE s_axilite port=dst     bundle=control
#pragma HLS INTERFACE s_axilite port=return  bundle=control

    /* Build the blur hardware once and use it for both stages 1 and 3. */
#pragma HLS ALLOCATION function instances=blur_pass limit=1

    xray_gaussian(src, dst);        /* stage 1 */
    xray_clahe(dst, scratch);       /* stage 2 */
    xray_unsharp(scratch, dst);     /* stage 3 */
}

#elif defined(XRAY_V2)
/* ===========================================================================
 * v2 -- the same three stages in TWO passes instead of four
 * ===========================================================================
 *
 * v1 writes every stage's result to DDR and reads it back for the next stage:
 * seven full-frame transfers and four passes. v2 keeps the arithmetic
 * byte-for-byte identical and only changes WHERE the pixels flow:
 *
 *   pass 1   src --blur--> denoised --+--> scratch (DDR, for pass 2)
 *                                     +--> CLAHE histograms (on chip)
 *            build the 16 CLAHE curves (on chip, tiny)
 *   pass 2   scratch --CLAHE map--> line buffer --unsharp--> dst
 *
 * The trick in pass 2: the unsharp stage is a 5x5 window over the CLAHE
 * output, so instead of storing the CLAHE image and re-reading it, every
 * denoised pixel is mapped through the CLAHE curves at the moment it enters
 * the unsharp line buffer. Border rows are handled exactly as in v1 (rows are
 * clamped, so row 0 is mapped more than once -- it gives the same value each
 * time), so the output is bit-exact with v1 and with pipeline.py.
 *
 * Four full-frame transfers instead of seven, two passes instead of four.
 * Same three ports, same register map: in Vivado this is an "Upgrade IP",
 * and the PYNQ driver code does not change.
 */

/* CLAHE parameters that depend only on the ROW: computed once per row. */
static inline void clahe_row(int y, int &ty0, int &ty1, int &wy)
{
#pragma HLS INLINE
    const int yi = y - TILE_CENTER;
    wy  = yi & CLAHE_W_MASK;
    ty0 = clamp_tile(yi >> CLAHE_TILE_SHIFT);
    ty1 = clamp_tile((yi >> CLAHE_TILE_SHIFT) + 1);
}

/* One pixel through the CLAHE curves: identical arithmetic to xray_clahe. */
static inline pixel_t clahe_pixel(const pixel_t lut[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS],
                                  int v, int x, int ty0, int ty1, int wy)
{
#pragma HLS INLINE
    const int xi  = x - TILE_CENTER;
    const int wx  = xi & CLAHE_W_MASK;
    const int tx0 = clamp_tile(xi >> CLAHE_TILE_SHIFT);
    const int tx1 = clamp_tile((xi >> CLAHE_TILE_SHIFT) + 1);
    const int a = (int)lut[ty0][tx0][v];
    const int b = (int)lut[ty0][tx1][v];
    const int c = (int)lut[ty1][tx0][v];
    const int d = (int)lut[ty1][tx1][v];
    const int top = a * (CLAHE_W_ONE - wx) + b * wx;
    const int bot = c * (CLAHE_W_ONE - wx) + d * wx;
    return blend_round(top * (CLAHE_W_ONE - wy) + bot * wy);
}

/* ------------------------------------------------------------------ pass 1
 * The v1 blur, plus: every blurred pixel is also counted into its tile's
 * histogram as it is produced (the same forwarding-register trick as the v1
 * counting loop, so no false DEPENDENCE promise is needed). */
static void pass1_blur_count(const pixel_t *src, pixel_t *den,
                             hist_t hist[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS])
{
    pixel_t lb[LB_ROWS][IMG_SIZE];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1
    pixel_t win[KERNEL_SIZE][KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=win complete dim=0

P1_PRELOAD_ROW:
    for (int k = 0; k < KERNEL_SIZE; k++) {
        const int r = clamp_coord(k - KERNEL_RADIUS);
    P1_PRELOAD_COL:
        for (int x = 0; x < IMG_SIZE; x++) {
#pragma HLS PIPELINE II=1
            lb[k][x] = src[r * IMG_SIZE + x];
        }
    }

    int base = 0;
    int prev_addr = -1;
    hist_t prev_val = 0;
P1_ROW:
    for (int y = 0; y < IMG_SIZE; y++) {
        int s[KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=s complete dim=0
        for (int k = 0; k < KERNEL_SIZE; k++) {
            int t = base + k;
            if (t >= LB_ROWS) t -= LB_ROWS;
            s[k] = t;
        }
        int wslot = base + KERNEL_SIZE;
        if (wslot >= LB_ROWS) wslot -= LB_ROWS;
        const int next_row = clamp_coord(y + 1 + KERNEL_RADIUS);
        const int ty = y >> CLAHE_TILE_SHIFT;

        for (int k = 0; k < KERNEL_SIZE; k++) {
            const pixel_t v = lb[s[k]][0];
            for (int j = 0; j < KERNEL_SIZE; j++) win[k][j] = v;
        }
        lb[wslot][0] = src[next_row * IMG_SIZE];

    P1_COL:
        for (int xx = 1; xx < IMG_SIZE + KERNEL_RADIUS; xx++) {
#pragma HLS PIPELINE II=1
            /* The histogram update is load -> +1 -> store. Done in ONE clock
             * cycle that chain is about 9.8 ns with 32-bit counters (1024),
             * too long for 100 MHz, and HLS falls back to II=2 (half speed).
             *
             * This pragma lets HLS spread the chain over two cycles. It is an
             * HONEST statement, unlike `inter false`: it says the real
             * read-after-write dependence starts at distance 2. Distance 1 --
             * the next pixel reading a bin before this pixel's store has
             * landed -- cannot cause an error, because that pixel takes the
             * count from the forwarding register (prev_addr / prev_val)
             * instead of from memory. Checked by emulating exactly that
             * late-store timing on real, flat and alternating images. */
#pragma HLS DEPENDENCE variable=hist type=inter direction=RAW distance=2 dependent=true
            const int c = (xx < IMG_SIZE) ? xx : (IMG_SIZE - 1);
            for (int k = 0; k < KERNEL_SIZE; k++) {
                for (int j = 0; j < KERNEL_SIZE - 1; j++) win[k][j] = win[k][j + 1];
                win[k][KERNEL_SIZE - 1] = lb[s[k]][c];
            }
            if (xx < IMG_SIZE) lb[wslot][xx] = src[next_row * IMG_SIZE + xx];

            const int x = xx - KERNEL_RADIUS;
            if (x >= 0) {
                int acc = 0;
                for (int ky = 0; ky < KERNEL_SIZE; ky++)
                    for (int kx = 0; kx < KERNEL_SIZE; kx++)
                        acc += (int)win[ky][kx] * GAUSS_KERNEL[ky][kx];
                const pixel_t blurred = gauss_round(acc);
                den[y * IMG_SIZE + x] = blurred;

                const int tx   = x >> CLAHE_TILE_SHIFT;
                const int v    = (int)blurred;
                const int addr = ((ty * CLAHE_TILES + tx) << CLAHE_BIN_SHIFT) + v;
                const hist_t cur = (addr == prev_addr) ? prev_val : hist[ty][tx][v];
                const hist_t nxt = (hist_t)(cur + 1);
                hist[ty][tx][v] = nxt;
                prev_addr = addr;
                prev_val  = nxt;
            }
        }
        base++;
        if (base >= LB_ROWS) base = 0;
    }
}

/* ------------------------------------------------------------------ pass 2
 * The v1 unsharp pass, except that every pixel is mapped through the CLAHE
 * curves on its way INTO the line buffer. Everything after that point is the
 * v1 code unchanged. */
static void pass2_clahe_unsharp(const pixel_t *den, pixel_t *dst,
                                const pixel_t lut[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS])
{
    pixel_t lb[LB_ROWS][IMG_SIZE];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1
    pixel_t win[KERNEL_SIZE][KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=win complete dim=0

P2_PRELOAD_ROW:
    for (int k = 0; k < KERNEL_SIZE; k++) {
        const int r = clamp_coord(k - KERNEL_RADIUS);
        int ty0, ty1, wy;
        clahe_row(r, ty0, ty1, wy);
    P2_PRELOAD_COL:
        for (int x = 0; x < IMG_SIZE; x++) {
#pragma HLS PIPELINE II=1
            lb[k][x] = clahe_pixel(lut, (int)den[r * IMG_SIZE + x], x, ty0, ty1, wy);
        }
    }

    int base = 0;
P2_ROW:
    for (int y = 0; y < IMG_SIZE; y++) {
        int s[KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=s complete dim=0
        for (int k = 0; k < KERNEL_SIZE; k++) {
            int t = base + k;
            if (t >= LB_ROWS) t -= LB_ROWS;
            s[k] = t;
        }
        int wslot = base + KERNEL_SIZE;
        if (wslot >= LB_ROWS) wslot -= LB_ROWS;
        const int next_row = clamp_coord(y + 1 + KERNEL_RADIUS);
        int ty0, ty1, wy;
        clahe_row(next_row, ty0, ty1, wy);

        for (int k = 0; k < KERNEL_SIZE; k++) {
            const pixel_t v = lb[s[k]][0];
            for (int j = 0; j < KERNEL_SIZE; j++) win[k][j] = v;
        }
        lb[wslot][0] = clahe_pixel(lut, (int)den[next_row * IMG_SIZE], 0, ty0, ty1, wy);

    P2_COL:
        for (int xx = 1; xx < IMG_SIZE + KERNEL_RADIUS; xx++) {
#pragma HLS PIPELINE II=1
            const int c = (xx < IMG_SIZE) ? xx : (IMG_SIZE - 1);
            for (int k = 0; k < KERNEL_SIZE; k++) {
                for (int j = 0; j < KERNEL_SIZE - 1; j++) win[k][j] = win[k][j + 1];
                win[k][KERNEL_SIZE - 1] = lb[s[k]][c];
            }
            if (xx < IMG_SIZE)
                lb[wslot][xx] = clahe_pixel(lut, (int)den[next_row * IMG_SIZE + xx],
                                            xx, ty0, ty1, wy);

            const int x = xx - KERNEL_RADIUS;
            if (x >= 0) {
                int acc = 0;
                for (int ky = 0; ky < KERNEL_SIZE; ky++)
                    for (int kx = 0; kx < KERNEL_SIZE; kx++)
                        acc += (int)win[ky][kx] * GAUSS_KERNEL[ky][kx];
                const pixel_t blurred = gauss_round(acc);
                const int orig   = (int)win[KERNEL_RADIUS][KERNEL_RADIUS];
                const int detail = orig - (int)blurred;
                dst[y * IMG_SIZE + x] = clip_pixel(orig + unsharp_boost(detail));
            }
        }
        base++;
        if (base >= LB_ROWS) base = 0;
    }
}

/* ---------------------------------------------------------------- v2 top */
void xray_enhance(const pixel_t *src, pixel_t *scratch, pixel_t *dst)
{
#pragma HLS INTERFACE m_axi port=src     offset=slave bundle=gmem0 depth=1048576
#pragma HLS INTERFACE m_axi port=scratch offset=slave bundle=gmem1 depth=1048576
#pragma HLS INTERFACE m_axi port=dst     offset=slave bundle=gmem2 depth=1048576
#pragma HLS INTERFACE s_axilite port=src     bundle=control
#pragma HLS INTERFACE s_axilite port=scratch bundle=control
#pragma HLS INTERFACE s_axilite port=dst     bundle=control
#pragma HLS INTERFACE s_axilite port=return  bundle=control

    static hist_t hist[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS];
    static pixel_t lut[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS];
#pragma HLS ARRAY_PARTITION variable=lut complete dim=1
#pragma HLS ARRAY_PARTITION variable=lut complete dim=2

V2_ZERO_TY:
    for (int ty = 0; ty < CLAHE_TILES; ty++)
    V2_ZERO_TX:
        for (int tx = 0; tx < CLAHE_TILES; tx++)
        V2_ZERO_B:
            for (int b = 0; b < CLAHE_BINS; b++) {
#pragma HLS PIPELINE II=1
                hist[ty][tx][b] = 0;
            }

    pass1_blur_count(src, scratch, hist);       /* src -> denoised + histograms */

V2_LUT_TY:
    for (int ty = 0; ty < CLAHE_TILES; ty++)
    V2_LUT_TX:
        for (int tx = 0; tx < CLAHE_TILES; tx++)
            build_lut(hist[ty][tx], lut[ty][tx]);

    pass2_clahe_unsharp(scratch, dst, lut);    /* denoised -> CLAHE -> unsharp */
}
#else  /* XRAY_V3 */
/* ===========================================================================
 * v3 -- v2's two passes, TWO PIXELS PER CLOCK
 * ===========================================================================
 *
 * Same two passes, same arithmetic, same three ports and register map. What
 * changes is the width of everything:
 *
 *   - memory: every transfer carries a pixel pair (16 bits; the even column
 *     is the low byte, which is simply how a uint8 image sits in memory);
 *   - line buffers hold pairs, so each row still needs one access per clock;
 *   - the 5x5 window becomes 5x6 and produces two outputs per clock;
 *   - histograms: two pixels per clock could hit the SAME bin in the SAME
 *     cycle, so each tile gets two half-histograms, one for even columns and
 *     one for odd. Each half sees one update per clock (exactly the v2 case,
 *     same forwarding register, same distance-2 dependence), and the halves
 *     are added when the curves are built. Each half counts at most half a
 *     tile (32768 at 1024), so 16 bits are enough again;
 *   - CLAHE curves are stored twice (one copy per pixel of the pair), so each
 *     copy is read at a single address per clock, as in v1 and v2.
 *
 * Why a pair never straddles anything: tiles are 128 or 256 pixels wide and
 * the blend centres sit at even columns, so both pixels of a pair always use
 * the same two tiles; only the blend weight differs (by exactly one).
 */

static inline pair_t pack2(pixel_t a, pixel_t b) { return (pair_t)((unsigned)a | ((unsigned)b << 8)); }
static inline pixel_t lo8(pair_t w) { return (pixel_t)(w & 0xFF); }
static inline pixel_t hi8(pair_t w) { return (pixel_t)(w >> 8); }

#define PAIRS (IMG_SIZE / 2)

static inline void v3_clahe_row(int y, int &ty0, int &ty1, int &wy)
{
#pragma HLS INLINE
    const int yi = y - TILE_CENTER;
    wy  = yi & CLAHE_W_MASK;
    ty0 = clamp_tile(yi >> CLAHE_TILE_SHIFT);
    ty1 = clamp_tile((yi >> CLAHE_TILE_SHIFT) + 1);
}

static inline pixel_t v3_blend(int a, int b, int c, int d, int wx, int wy)
{
#pragma HLS INLINE
    const int top = a * (CLAHE_W_ONE - wx) + b * wx;
    const int bot = c * (CLAHE_W_ONE - wx) + d * wx;
    return blend_round(top * (CLAHE_W_ONE - wy) + bot * wy);
}

/* Both pixels of pair j through the CLAHE curves (columns 2j and 2j+1). */
static inline pair_t v3_clahe_pair(const pixel_t lutA[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS],
                                   const pixel_t lutB[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS],
                                   pair_t w, int j, int ty0, int ty1, int wy)
{
#pragma HLS INLINE
    const int xi  = 2 * j - TILE_CENTER;          /* even */
    const int wx0 = xi & CLAHE_W_MASK;            /* column 2j   */
    const int wx1 = wx0 + 1;                      /* column 2j+1: same tiles */
    const int tx0 = clamp_tile(xi >> CLAHE_TILE_SHIFT);
    const int tx1 = clamp_tile((xi >> CLAHE_TILE_SHIFT) + 1);
    const int va = (int)lo8(w), vb = (int)hi8(w);
    const pixel_t pa = v3_blend(lutA[ty0][tx0][va], lutA[ty0][tx1][va],
                                lutA[ty1][tx0][va], lutA[ty1][tx1][va], wx0, wy);
    const pixel_t pb = v3_blend(lutB[ty0][tx0][vb], lutB[ty0][tx1][vb],
                                lutB[ty1][tx0][vb], lutB[ty1][tx1][vb], wx1, wy);
    return pack2(pa, pb);
}

/* One histogram update with the v2 forwarding register. */
static inline void v3_count(uint16_t h[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS],
                            int ty, int tx, int v, int &prev_addr, uint16_t &prev_val)
{
#pragma HLS INLINE
    const int addr = ((ty * CLAHE_TILES + tx) << CLAHE_BIN_SHIFT) + v;
    const uint16_t cur = (addr == prev_addr) ? prev_val : h[ty][tx][v];
    const uint16_t nxt = (uint16_t)(cur + 1);
    h[ty][tx][v] = nxt;
    prev_addr = addr;
    prev_val  = nxt;
}

/* ------------------------------------------------------------------ pass 1
 * src pairs --blur x2--> denoised pairs (to scratch) + even/odd histograms. */
static void v3_pass1(const pair_t *src, pair_t *den,
                     uint16_t hE[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS],
                     uint16_t hO[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS])
{
    pair_t lb[LB_ROWS][PAIRS];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1
    pixel_t win[KERNEL_SIZE][KERNEL_SIZE + 1];          /* 5 x 6 */
#pragma HLS ARRAY_PARTITION variable=win complete dim=0

V3P1_PRELOAD_ROW:
    for (int k = 0; k < KERNEL_SIZE; k++) {
        const int r = clamp_coord(k - KERNEL_RADIUS);
    V3P1_PRELOAD_COL:
        for (int j = 0; j < PAIRS; j++) {
#pragma HLS PIPELINE II=1
            lb[k][j] = src[r * PAIRS + j];
        }
    }

    int base = 0;
    int pa_E = -1, pa_O = -1;
    uint16_t pv_E = 0, pv_O = 0;
V3P1_ROW:
    for (int y = 0; y < IMG_SIZE; y++) {
        int s[KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=s complete dim=0
        for (int k = 0; k < KERNEL_SIZE; k++) {
            int t = base + k;
            if (t >= LB_ROWS) t -= LB_ROWS;
            s[k] = t;
        }
        int wslot = base + KERNEL_SIZE;
        if (wslot >= LB_ROWS) wslot -= LB_ROWS;
        const int next_row = clamp_coord(y + 1 + KERNEL_RADIUS);
        const int ty = y >> CLAHE_TILE_SHIFT;

        /* window columns -2..1: columns -2 and -1 repeat column 0 */
        for (int k = 0; k < KERNEL_SIZE; k++) {
            const pair_t p0 = lb[s[k]][0];
            win[k][0] = lo8(p0); win[k][1] = lo8(p0);
            win[k][2] = lo8(p0); win[k][3] = hi8(p0);
        }
        lb[wslot][0] = src[next_row * PAIRS];

    V3P1_COL:
        for (int jj = 1; jj <= PAIRS; jj++) {
#pragma HLS PIPELINE II=1
            /* Each half-histogram gets one update per clock; the forwarding
             * register covers distance 1, so the honest dependence is at
             * distance 2 (see pass1_blur_count in v2). */
#pragma HLS DEPENDENCE variable=hE type=inter direction=RAW distance=2 dependent=true
#pragma HLS DEPENDENCE variable=hO type=inter direction=RAW distance=2 dependent=true
            for (int k = 0; k < KERNEL_SIZE; k++) {
                pixel_t n0, n1;
                if (jj < PAIRS) {
                    const pair_t np = lb[s[k]][jj];
                    n0 = lo8(np); n1 = hi8(np);
                } else {                                   /* columns N, N+1 repeat N-1 */
                    n0 = win[k][3]; n1 = win[k][3];
                }
                win[k][4] = n0; win[k][5] = n1;
            }
            if (jj < PAIRS) lb[wslot][jj] = src[next_row * PAIRS + jj];

            const int j = jj - 1;                          /* output columns 2j, 2j+1 */
            int acc0 = 0, acc1 = 0;
            for (int ky = 0; ky < KERNEL_SIZE; ky++)
                for (int kx = 0; kx < KERNEL_SIZE; kx++) {
                    acc0 += (int)win[ky][kx]     * GAUSS_KERNEL[ky][kx];
                    acc1 += (int)win[ky][kx + 1] * GAUSS_KERNEL[ky][kx];
                }
            const pixel_t b0 = gauss_round(acc0);
            const pixel_t b1 = gauss_round(acc1);
            den[y * PAIRS + j] = pack2(b0, b1);

            const int tx = (2 * j) >> CLAHE_TILE_SHIFT;
            v3_count(hE, ty, tx, (int)b0, pa_E, pv_E);
            v3_count(hO, ty, tx, (int)b1, pa_O, pv_O);

            for (int k = 0; k < KERNEL_SIZE; k++) {        /* slide by two */
                win[k][0] = win[k][2]; win[k][1] = win[k][3];
                win[k][2] = win[k][4]; win[k][3] = win[k][5];
            }
        }
        base++;
        if (base >= LB_ROWS) base = 0;
    }
}

/* The v1/v2 curve builder, fed by the sum of the two halves and writing both
 * copies of the curve. Arithmetic unchanged. */
static void v3_build_lut(const uint16_t hE[CLAHE_BINS], const uint16_t hO[CLAHE_BINS],
                         pixel_t lutA[CLAHE_BINS], pixel_t lutB[CLAHE_BINS])
{
    int hist[CLAHE_BINS];
    int excess = 0;
V3_CLIP:
    for (int b = 0; b < CLAHE_BINS; b++) {
#pragma HLS PIPELINE II=1
        const int h = (int)hE[b] + (int)hO[b];
        if (h > CLAHE_CLIP_HEIGHT) {
            excess += h - CLAHE_CLIP_HEIGHT;
            hist[b] = CLAHE_CLIP_HEIGHT;
        } else {
            hist[b] = h;
        }
    }
    const int bonus     = excess >> CLAHE_BIN_SHIFT;
    const int remainder = excess & CLAHE_BIN_MASK;
V3_SPREAD:
    for (int b = 0; b < CLAHE_BINS; b++) {
#pragma HLS PIPELINE II=1
        hist[b] += bonus;
    }
    if (remainder) {
        const int stride = CLAHE_BINS / remainder;
    V3_REMAINDER:
        for (int i = 0; i < CLAHE_BINS; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=255 avg=100
            if (i >= remainder) break;
            hist[(i * stride) & CLAHE_BIN_MASK] += 1;
        }
    }
    int cdf = 0;
V3_CDF:
    for (int b = 0; b < CLAHE_BINS; b++) {
#pragma HLS PIPELINE II=1
        cdf += hist[b];
        const pixel_t v = (pixel_t)((cdf * MAX_VAL) >> CLAHE_CDF_SHIFT);
        lutA[b] = v;
        lutB[b] = v;
    }
}

/* ------------------------------------------------------------------ pass 2
 * denoised pairs --CLAHE x2--> line buffer --unsharp x2--> dst pairs. */
static void v3_pass2(const pair_t *den, pair_t *dst,
                     const pixel_t lutA[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS],
                     const pixel_t lutB[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS])
{
    pair_t lb[LB_ROWS][PAIRS];
#pragma HLS ARRAY_PARTITION variable=lb complete dim=1
    pixel_t win[KERNEL_SIZE][KERNEL_SIZE + 1];
#pragma HLS ARRAY_PARTITION variable=win complete dim=0

V3P2_PRELOAD_ROW:
    for (int k = 0; k < KERNEL_SIZE; k++) {
        const int r = clamp_coord(k - KERNEL_RADIUS);
        int ty0, ty1, wy;
        v3_clahe_row(r, ty0, ty1, wy);
    V3P2_PRELOAD_COL:
        for (int j = 0; j < PAIRS; j++) {
#pragma HLS PIPELINE II=1
            lb[k][j] = v3_clahe_pair(lutA, lutB, den[r * PAIRS + j], j, ty0, ty1, wy);
        }
    }

    int base = 0;
V3P2_ROW:
    for (int y = 0; y < IMG_SIZE; y++) {
        int s[KERNEL_SIZE];
#pragma HLS ARRAY_PARTITION variable=s complete dim=0
        for (int k = 0; k < KERNEL_SIZE; k++) {
            int t = base + k;
            if (t >= LB_ROWS) t -= LB_ROWS;
            s[k] = t;
        }
        int wslot = base + KERNEL_SIZE;
        if (wslot >= LB_ROWS) wslot -= LB_ROWS;
        const int next_row = clamp_coord(y + 1 + KERNEL_RADIUS);
        int ty0, ty1, wy;
        v3_clahe_row(next_row, ty0, ty1, wy);

        for (int k = 0; k < KERNEL_SIZE; k++) {
            const pair_t p0 = lb[s[k]][0];
            win[k][0] = lo8(p0); win[k][1] = lo8(p0);
            win[k][2] = lo8(p0); win[k][3] = hi8(p0);
        }
        lb[wslot][0] = v3_clahe_pair(lutA, lutB, den[next_row * PAIRS], 0, ty0, ty1, wy);

    V3P2_COL:
        for (int jj = 1; jj <= PAIRS; jj++) {
#pragma HLS PIPELINE II=1
            for (int k = 0; k < KERNEL_SIZE; k++) {
                pixel_t n0, n1;
                if (jj < PAIRS) {
                    const pair_t np = lb[s[k]][jj];
                    n0 = lo8(np); n1 = hi8(np);
                } else {
                    n0 = win[k][3]; n1 = win[k][3];
                }
                win[k][4] = n0; win[k][5] = n1;
            }
            if (jj < PAIRS)
                lb[wslot][jj] = v3_clahe_pair(lutA, lutB, den[next_row * PAIRS + jj],
                                              jj, ty0, ty1, wy);

            const int j = jj - 1;
            int acc0 = 0, acc1 = 0;
            for (int ky = 0; ky < KERNEL_SIZE; ky++)
                for (int kx = 0; kx < KERNEL_SIZE; kx++) {
                    acc0 += (int)win[ky][kx]     * GAUSS_KERNEL[ky][kx];
                    acc1 += (int)win[ky][kx + 1] * GAUSS_KERNEL[ky][kx];
                }
            const int o0 = (int)win[KERNEL_RADIUS][KERNEL_RADIUS];       /* column 2j   */
            const int o1 = (int)win[KERNEL_RADIUS][KERNEL_RADIUS + 1];   /* column 2j+1 */
            const pixel_t r0 = clip_pixel(o0 + unsharp_boost(o0 - (int)gauss_round(acc0)));
            const pixel_t r1 = clip_pixel(o1 + unsharp_boost(o1 - (int)gauss_round(acc1)));
            dst[y * PAIRS + j] = pack2(r0, r1);

            for (int k = 0; k < KERNEL_SIZE; k++) {
                win[k][0] = win[k][2]; win[k][1] = win[k][3];
                win[k][2] = win[k][4]; win[k][3] = win[k][5];
            }
        }
        base++;
        if (base >= LB_ROWS) base = 0;
    }
}

/* ---------------------------------------------------------------- v3 top */
void xray_enhance(const pair_t *src, pair_t *scratch, pair_t *dst)
{
#pragma HLS INTERFACE m_axi port=src     offset=slave bundle=gmem0 depth=524288
#pragma HLS INTERFACE m_axi port=scratch offset=slave bundle=gmem1 depth=524288
#pragma HLS INTERFACE m_axi port=dst     offset=slave bundle=gmem2 depth=524288
#pragma HLS INTERFACE s_axilite port=src     bundle=control
#pragma HLS INTERFACE s_axilite port=scratch bundle=control
#pragma HLS INTERFACE s_axilite port=dst     bundle=control
#pragma HLS INTERFACE s_axilite port=return  bundle=control

    static uint16_t hE[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS];
    static uint16_t hO[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS];
    static pixel_t lutA[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS];
    static pixel_t lutB[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS];
#pragma HLS ARRAY_PARTITION variable=lutA complete dim=1
#pragma HLS ARRAY_PARTITION variable=lutA complete dim=2
#pragma HLS ARRAY_PARTITION variable=lutB complete dim=1
#pragma HLS ARRAY_PARTITION variable=lutB complete dim=2

V3_ZERO_TY:
    for (int ty = 0; ty < CLAHE_TILES; ty++)
    V3_ZERO_TX:
        for (int tx = 0; tx < CLAHE_TILES; tx++)
        V3_ZERO_B:
            for (int b = 0; b < CLAHE_BINS; b++) {
#pragma HLS PIPELINE II=1
                hE[ty][tx][b] = 0;
                hO[ty][tx][b] = 0;
            }

    v3_pass1(src, scratch, hE, hO);

V3_LUT_TY:
    for (int ty = 0; ty < CLAHE_TILES; ty++)
    V3_LUT_TX:
        for (int tx = 0; tx < CLAHE_TILES; tx++)
            v3_build_lut(hE[ty][tx], hO[ty][tx], lutA[ty][tx], lutB[ty][tx]);

    v3_pass2(scratch, dst, lutA, lutB);
}
#endif /* variants */
