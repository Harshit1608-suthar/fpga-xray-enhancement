/*
 * tb_xray_enhance.cpp
 * -------------------
 * The C testbench. In Vitis HLS this is the file you add under "Test Bench",
 * and "Run C Simulation" runs it. It returns 0 for pass and 1 for fail, which
 * is how Vitis decides whether the simulation succeeded.
 *
 * RUN IT ON YOUR LAPTOP FIRST -- you do not need Vitis or the board:
 *
 *     cd hls && make test
 *
 * WHAT IT PROVES, IN ORDER OF IMPORTANCE
 * ---------------------------------------------------------------------------
 * 1. The C++ produces byte-for-byte the same pixels as pipeline.py, at EVERY
 *    stage, not just at the output. This is the whole point. If it passes,
 *    your FPGA results are directly comparable with your CPU results, and any
 *    difference you later see on the board is a hardware or data-movement
 *    problem rather than an arithmetic one -- which halves your debugging.
 *
 * 2. The fast line-buffer version agrees with a slow, obvious version written
 *    directly from the Python. Those two are independent code paths. If both
 *    agree with each other AND with the golden files, then three
 *    implementations agree, and the chance of a shared mistake is small.
 *
 *    This matters more than it sounds. A golden file only proves "the C++
 *    matches this one image". The naive cross-check proves the line buffer is
 *    actually wired correctly -- the border handling, the window alignment,
 *    the one-row prefetch -- rather than being wrong in a way that happens not
 *    to show on this particular picture.
 *
 * 3. The arithmetic assumptions the port depends on are true on this compiler:
 *    that >> on a negative signed int rounds down, that & works on negatives,
 *    and that the blend really does overflow 16 bits so int32 is required.
 *
 * WHY EACH STAGE IS CHECKED SEPARATELY
 * ---------------------------------------------------------------------------
 * Stage 3 computes original + (K*(original - blurred) + 8 >> 4), and the
 * blurred term is an average of 25 neighbours. So an error of one gray level
 * arriving from stage 2 leaves stage 3 as roughly three. If you only compared
 * the final image, a stage-2 bug would look like a stage-3 bug, and you would
 * spend the evening rewriting correct code.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "xray_enhance.h"

/* ========================================================================
 * PGM file reading
 * ========================================================================
 * PGM is the simplest image format that exists, which is exactly why the
 * golden files use it. A tiny header in ASCII, then the pixels as raw bytes.
 * No library, no PNG decoder, nothing to install -- the same four files are
 * read by Python (io_utils.load_pgm) and by this C++.
 *
 *     P5            "binary grayscale"
 *     512 512       width height
 *     255           maximum value
 *     <262144 raw bytes>
 */
static int read_pgm(const char *path, pixel_t *out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return 0;

    char magic[3] = {0, 0, 0};
    if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P5") != 0) {
        fprintf(stderr, "  %s: not a binary PGM (magic '%s')\n", path, magic);
        fclose(f);
        return 0;
    }

    /* Three numbers, skipping whitespace and '#' comment lines. */
    int vals[3];
    for (int i = 0; i < 3; i++) {
        int c;
        do {
            c = fgetc(f);
            if (c == '#') { while (c != '\n' && c != EOF) c = fgetc(f); }
        } while (c == ' ' || c == '\t' || c == '\n' || c == '\r');
        ungetc(c, f);
        if (fscanf(f, "%d", &vals[i]) != 1) { fclose(f); return 0; }
    }
    fgetc(f);                      /* the single whitespace before the pixels */

    if (vals[0] != IMG_SIZE || vals[1] != IMG_SIZE || vals[2] != MAX_VAL) {
        fprintf(stderr, "  %s: expected %dx%d maxval %d, found %dx%d maxval %d\n",
                path, IMG_SIZE, IMG_SIZE, MAX_VAL, vals[0], vals[1], vals[2]);
        fclose(f);
        return 0;
    }

    const size_t got = fread(out, 1, IMG_PIXELS, f);
    fclose(f);
    if (got != (size_t)IMG_PIXELS) {
        fprintf(stderr, "  %s: short read, %zu of %d bytes\n",
                path, got, IMG_PIXELS);
        return 0;
    }
    return 1;
}

/* Where to look for results/golden/. C simulation does not run from your
 * project directory -- Vitis runs it from somewhere inside solution1/csim --
 * so a single relative path will not do. Either pass the directory as the
 * first argument, or let this list find it.
 *
 * In the Vitis HLS GUI you can also set it under
 *     Project > Project Settings > Simulation > Input Arguments
 */
static const char *CANDIDATES[] = {
    "../results/golden",
    "results/golden",
    "../../results/golden",
    "../../../results/golden",
    "../../../../results/golden",
    "../../../../../results/golden",
};

/* ========================================================================
 * The naive reference -- the independent second opinion
 * ========================================================================
 * Written to look as much like pipeline.py as C++ allows: read neighbours
 * straight out of the array, clamp the coordinates, no line buffers, no
 * windows, no cleverness. Slow and obviously correct.
 *
 * It is in the testbench and not in the design on purpose. It must never be
 * synthesised and must never be mistaken for the thing that goes on the board.
 */
static void naive_gaussian(const pixel_t *src, pixel_t *dst)
{
    for (int y = 0; y < IMG_SIZE; y++)
        for (int x = 0; x < IMG_SIZE; x++) {
            int acc = 0;
            for (int ky = -KERNEL_RADIUS; ky <= KERNEL_RADIUS; ky++)
                for (int kx = -KERNEL_RADIUS; kx <= KERNEL_RADIUS; kx++) {
                    const int yy = clamp_coord(y + ky);
                    const int xx = clamp_coord(x + kx);
                    acc += (int)src[yy * IMG_SIZE + xx]
                           * GAUSS_KERNEL[ky + KERNEL_RADIUS][kx + KERNEL_RADIUS];
                }
            dst[y * IMG_SIZE + x] = gauss_round(acc);
        }
}

/* Line-for-line from pipeline._tile_lut. */
static void naive_tile_lut(const pixel_t *src, int ty, int tx, pixel_t *lut)
{
    int hist[CLAHE_BINS];
    for (int b = 0; b < CLAHE_BINS; b++) hist[b] = 0;

    for (int y = 0; y < CLAHE_TILE_SIZE; y++)
        for (int x = 0; x < CLAHE_TILE_SIZE; x++)
            hist[src[(ty * CLAHE_TILE_SIZE + y) * IMG_SIZE
                     + tx * CLAHE_TILE_SIZE + x]]++;

    int excess = 0;
    for (int b = 0; b < CLAHE_BINS; b++)
        if (hist[b] > CLAHE_CLIP_HEIGHT) {
            excess += hist[b] - CLAHE_CLIP_HEIGHT;
            hist[b] = CLAHE_CLIP_HEIGHT;
        }

    const int bonus = excess >> CLAHE_BIN_SHIFT;
    const int rem   = excess & CLAHE_BIN_MASK;
    for (int b = 0; b < CLAHE_BINS; b++) hist[b] += bonus;
    if (rem) {
        const int stride = CLAHE_BINS / rem;
        for (int i = 0; i < rem; i++) hist[(i * stride) & CLAHE_BIN_MASK] += 1;
    }

    int cdf = 0;
    for (int b = 0; b < CLAHE_BINS; b++) {
        cdf += hist[b];
        lut[b] = (pixel_t)((cdf * MAX_VAL) >> CLAHE_CDF_SHIFT);
    }

    /* The invariant the >> CLAHE_CDF_SHIFT depends on. Checked here on every
     * tile of every run, because if it ever stops holding, the LUT silently
     * stops spanning 0..255 and the contrast quietly gets worse. */
    if (cdf != CLAHE_TILE_PIXELS)
        fprintf(stderr, "  tile (%d,%d): CDF ends at %d, expected %d\n",
                ty, tx, cdf, CLAHE_TILE_PIXELS);
}

static void naive_clahe(const pixel_t *src, pixel_t *dst)
{
    static pixel_t lut[CLAHE_TILES][CLAHE_TILES][CLAHE_BINS];
    for (int ty = 0; ty < CLAHE_TILES; ty++)
        for (int tx = 0; tx < CLAHE_TILES; tx++)
            naive_tile_lut(src, ty, tx, lut[ty][tx]);

    for (int y = 0; y < IMG_SIZE; y++) {
        const int yi  = y - TILE_CENTER;
        const int wy  = yi & CLAHE_W_MASK;
        const int ty0 = clamp_tile(yi >> CLAHE_TILE_SHIFT);
        const int ty1 = clamp_tile((yi >> CLAHE_TILE_SHIFT) + 1);
        for (int x = 0; x < IMG_SIZE; x++) {
            const int xi  = x - TILE_CENTER;
            const int wx  = xi & CLAHE_W_MASK;
            const int tx0 = clamp_tile(xi >> CLAHE_TILE_SHIFT);
            const int tx1 = clamp_tile((xi >> CLAHE_TILE_SHIFT) + 1);
            const int v   = src[y * IMG_SIZE + x];
            const int a = lut[ty0][tx0][v], b = lut[ty0][tx1][v];
            const int c = lut[ty1][tx0][v], d = lut[ty1][tx1][v];
            const int top = a * (CLAHE_W_ONE - wx) + b * wx;
            const int bot = c * (CLAHE_W_ONE - wx) + d * wx;
            dst[y * IMG_SIZE + x] =
                blend_round(top * (CLAHE_W_ONE - wy) + bot * wy);
        }
    }
}

static void naive_unsharp(const pixel_t *src, pixel_t *dst)
{
    static pixel_t blurred[IMG_PIXELS];
    naive_gaussian(src, blurred);
    for (int i = 0; i < IMG_PIXELS; i++) {
        const int orig = (int)src[i];
        dst[i] = clip_pixel(orig + unsharp_boost(orig - (int)blurred[i]));
    }
}

/* ========================================================================
 * Comparison
 * ======================================================================== */
static int n_fail = 0;
static int n_pass = 0;

static void report(const char *what, const pixel_t *got, const pixel_t *want)
{
    int max_diff = 0, n_diff = 0;
    long sum_sq = 0;
    int first = -1;

    for (int i = 0; i < IMG_PIXELS; i++) {
        const int d = (int)got[i] - (int)want[i];
        const int a = d < 0 ? -d : d;
        if (a) {
            n_diff++;
            if (first < 0) first = i;
            if (a > max_diff) max_diff = a;
        }
        sum_sq += (long)d * d;
    }

    if (n_diff == 0) {
        printf("  PASS  %-44s bit-exact\n", what);
        n_pass++;
        return;
    }

    n_fail++;
    const double pct = 100.0 * n_diff / IMG_PIXELS;
    printf("  FAIL  %-44s %d pixels differ (%.3f%%), worst %d\n",
           what, n_diff, pct, max_diff);
    printf("        first at (row %d, col %d): got %d, want %d\n",
           first / IMG_SIZE, first % IMG_SIZE,
           (int)got[first], (int)want[first]);

    /* The two failure signatures you are most likely to see, named, so you do
     * not have to guess. */
    if (max_diff == 1)
        printf("        worst case is 1 gray level -- this is the rounding\n"
               "        bug. Look for a `/` that should be a `>>`, or a\n"
               "        missing rounding term (+128, +8192, +8).\n");
    if (max_diff > 32)
        printf("        large differences -- not rounding. Suspect border\n"
               "        handling, a window that is off by one row or column,\n"
               "        or an accumulator too narrow for the value.\n");
}

/* ======================================================================== */
int main(int argc, char **argv)
{
    printf("================================================================\n");
    printf("HLS BIT-EXACTNESS TESTBENCH\n");
    printf("  C++ pipeline vs the Python golden reference (pipeline.py _hw)\n");
    printf("  config contract 0x%08x\n", XRAY_CONTRACT_HASH);
    printf("================================================================\n");

    /* ------------------------------------------------------------------
     * 0. The assumptions everything else rests on.
     * ------------------------------------------------------------------
     * These are compiler facts, not project facts, and they are checked
     * because if any one of them is false on your toolchain then the port
     * cannot work and you want to know that in the first second rather than
     * after a day of staring at images. */
    printf("\n0. Arithmetic assumptions\n");
    printf("-------------------------\n");
    {
        /* Does >> on a negative signed int round DOWN, the way Python does?
         * C++20 guarantees it. Earlier standards left it up to the compiler.
         * Every real compiler floors, including the one inside Vitis HLS. */
        const int neg = -24;
        if ((neg >> UNSHARP_SHIFT) == -2) {
            printf("  PASS  signed >> rounds down: (-24 >> 4) == -2\n"); n_pass++;
        } else {
            printf("  FAIL  signed >> gave %d, expected -2. This compiler does\n"
                   "        not floor, and the unsharp stage cannot be made\n"
                   "        bit-exact without rewriting it.\n",
                   neg >> UNSHARP_SHIFT);
            n_fail++;
        }

        /* And the matching trap, stated out loud: division is NOT the same. */
        if ((neg / UNSHARP_DEN) == -1) {
            printf("  PASS  and / does NOT: (-24 / 16) == -1, so `/` would be\n"
                   "        wrong by one gray level on negative detail\n"); n_pass++;
        } else {
            printf("  FAIL  (-24 / 16) gave %d\n", neg / UNSHARP_DEN); n_fail++;
        }

        /* The blend relies on & working on a negative value, which it does
         * because of two's complement: -64 & 127 == 64. */
        const int xi = 0 - TILE_CENTER;
        if ((xi >> CLAHE_TILE_SHIFT) == -1 && (xi & CLAHE_W_MASK) == TILE_CENTER) {
            printf("  PASS  blend bit-slicing at the left edge: "
                   "%d >> %d == -1, %d & %d == %d\n",
                   xi, CLAHE_TILE_SHIFT, xi, CLAHE_W_MASK, TILE_CENTER); n_pass++;
        } else {
            printf("  FAIL  -64 >> 7 gave %d and -64 & 127 gave %d\n",
                   xi >> CLAHE_TILE_SHIFT, xi & CLAHE_W_MASK); n_fail++;
        }

        /* The width argument, demonstrated rather than asserted. */
        const int worst = MAX_VAL * CLAHE_W_ONE * CLAHE_W_ONE;
        const short as16 = (short)worst;
        if (sizeof(int) >= 4 && as16 != worst) {
            printf("  PASS  blend worst case %d needs >16 bits "
                   "(a short holds %d)\n", worst, (int)as16); n_pass++;
        } else {
            printf("  FAIL  width check did not behave as expected\n"); n_fail++;
        }
    }

    /* ------------------------------------------------------------------
     * 1. Load the golden files.
     * ------------------------------------------------------------------ */
    printf("\n1. Golden reference files\n");
    printf("-------------------------\n");

    static pixel_t src[IMG_PIXELS];
    static pixel_t gold1[IMG_PIXELS], gold2[IMG_PIXELS], gold3[IMG_PIXELS];

    char dir[512];
    int found = 0;

    if (argc > 1) {
        snprintf(dir, sizeof(dir), "%s", argv[1]);
        char probe[640];
        snprintf(probe, sizeof(probe), "%s/input.pgm", dir);
        found = read_pgm(probe, src);
        if (!found) printf("  the directory you passed does not have input.pgm\n");
    }
    if (!found) {
        for (unsigned i = 0; i < sizeof(CANDIDATES) / sizeof(CANDIDATES[0]); i++) {
            snprintf(dir, sizeof(dir), "%s", CANDIDATES[i]);
            char probe[640];
            snprintf(probe, sizeof(probe), "%s/input.pgm", dir);
            if (read_pgm(probe, src)) { found = 1; break; }
        }
    }
    if (!found) {
        printf("  COULD NOT FIND results/golden/input.pgm\n\n");
        printf("  Generate it first, from the project folder:\n");
        printf("      python run_baseline.py\n\n");
        printf("  Then either run this from the hls/ directory, or pass the\n");
        printf("  path as the first argument:\n");
        printf("      ./tb_xray /full/path/to/results/golden\n\n");
        printf("  In the Vitis HLS GUI the same thing goes in\n");
        printf("  Project Settings > Simulation > Input Arguments.\n");
        return 1;
    }
    printf("  found golden files in %s\n", dir);

    struct { const char *name; pixel_t *buf; } want[3] = {
        {"gold_stage1_gaussian.pgm", gold1},
        {"gold_stage2_clahe.pgm",    gold2},
        {"gold_stage3_unsharp.pgm",  gold3},
    };
    for (int i = 0; i < 3; i++) {
        char p[640];
        snprintf(p, sizeof(p), "%s/%s", dir, want[i].name);
        if (!read_pgm(p, want[i].buf)) {
            printf("  FAIL  could not read %s\n", want[i].name);
            return 1;
        }
    }
    printf("  all four images loaded, %dx%d, 8-bit\n", IMG_SIZE, IMG_SIZE);

    /* ------------------------------------------------------------------
     * 2. The naive version against the golden files.
     * ------------------------------------------------------------------
     * If this part fails, the arithmetic in xray_config.h disagrees with
     * config.py -- most likely you changed config.py and did not re-run
     * `python export_hls_header.py`. */
    printf("\n2. Naive C++ (written straight from pipeline.py) vs golden\n");
    printf("----------------------------------------------------------\n");

    static pixel_t n1[IMG_PIXELS], n2[IMG_PIXELS], n3[IMG_PIXELS];
    naive_gaussian(src, n1);  report("stage 1  Gaussian", n1, gold1);
    naive_clahe(gold1, n2);   report("stage 2  CLAHE", n2, gold2);
    naive_unsharp(gold2, n3); report("stage 3  unsharp", n3, gold3);

    /* Note what the two lines above do: each stage is fed the GOLDEN output of
     * the stage before it, not its own. That isolates the stage. If stage 2
     * were fed this C++'s own stage-1 output and stage 1 had a bug, stage 2
     * would fail too and you would have two mysteries instead of one. */

    /* ------------------------------------------------------------------
     * 3. The real design -- the one that gets synthesised.
     * ------------------------------------------------------------------ */
    printf("\n3. Synthesis target (line buffers) vs golden, stage by stage\n");
    printf("------------------------------------------------------------\n");

    static pixel_t h1[IMG_PIXELS], h2[IMG_PIXELS], h3[IMG_PIXELS];
    xray_gaussian(src, h1);   report("stage 1  xray_gaussian", h1, gold1);
    xray_clahe(gold1, h2);    report("stage 2  xray_clahe", h2, gold2);
    xray_unsharp(gold2, h3);  report("stage 3  xray_unsharp", h3, gold3);

    /* ------------------------------------------------------------------
     * 4. Naive against streaming -- the independent cross-check.
     * ------------------------------------------------------------------
     * This is the one that catches a line buffer that is subtly misaligned in
     * a way this particular image happens to hide. */
    printf("\n4. Line-buffer version vs naive version (independent paths)\n");
    printf("-----------------------------------------------------------\n");
    report("stage 1  line buffer == naive loop", h1, n1);
    report("stage 3  line buffer == naive loop", h3, n3);

    /* ------------------------------------------------------------------
     * 5. The top function, chained, the way the board will run it.
     * ------------------------------------------------------------------
     * Nothing is fed a golden image here. Errors accumulate exactly as they
     * will in hardware, so this is the end-to-end claim. */
    printf("\n5. xray_enhance() end to end, no golden images in between\n");
    printf("---------------------------------------------------------\n");

    static pixel_t scratch[IMG_PIXELS], out[IMG_PIXELS];
#ifdef XRAY_V3
    {   /* v3 takes pixel PAIRS; copy through properly typed buffers so the
         * call is valid C++ (no aliasing a uint8 array as uint16). The bytes
         * are laid out exactly as the board's DMA buffers will be. */
        static pair_t s16[IMG_PIXELS / 2], m16[IMG_PIXELS / 2], o16[IMG_PIXELS / 2];
        memcpy(s16, src, IMG_PIXELS);
        xray_enhance(s16, m16, o16);
        memcpy(out, o16, IMG_PIXELS);
        (void)scratch;
    }
#else
    xray_enhance(src, scratch, out);
#endif
#if defined(XRAY_V3)
    report("full pipeline output (v3, 2 px/clock)", out, gold3);
#elif defined(XRAY_V2)
    report("full pipeline output (v2, 2 passes)", out, gold3);
#else
    report("full pipeline output", out, gold3);
#endif

    /* ------------------------------------------------------------------
     * 6. The worst case for the histogram counters.
     * ------------------------------------------------------------------
     * Every pixel of a flat image lands in ONE bin, so that bin counts the
     * whole tile: 16384 at 512x512, 65536 at 1024x1024. 65536 is one more
     * than a 16-bit counter can hold, so if hist_t were too narrow the bin
     * would wrap to 0 and the curve would be garbage. Real X-rays never get
     * near this, which is exactly why the golden images cannot catch it.
     * The naive version counts in plain int, so it is the referee. */
    printf("\n6. Worst-case histogram: a flat image (one bin holds a whole tile)\n");
    printf("-----------------------------------------------------------------\n");
    {
        static pixel_t flat[IMG_PIXELS], f_hw[IMG_PIXELS], f_ref[IMG_PIXELS];
        for (int i = 0; i < IMG_PIXELS; i++) flat[i] = 100;
        xray_clahe(flat, f_hw);
        naive_clahe(flat, f_ref);
        report("flat image  xray_clahe == naive", f_hw, f_ref);

        /* The same worst case through the WHOLE top function, so the v2/v3
         * histogram paths (their own counters) are checked too. */
        static pixel_t r1[IMG_PIXELS], r2[IMG_PIXELS], r3[IMG_PIXELS];
        naive_gaussian(flat, r1);
        naive_clahe(r1, r2);
        naive_unsharp(r2, r3);
        static pixel_t f_out[IMG_PIXELS];
#ifdef XRAY_V3
        static pair_t fs[IMG_PIXELS / 2], fm[IMG_PIXELS / 2], fo[IMG_PIXELS / 2];
        memcpy(fs, flat, IMG_PIXELS);
        xray_enhance(fs, fm, fo);
        memcpy(f_out, fo, IMG_PIXELS);
#else
        static pixel_t f_mid[IMG_PIXELS];
        xray_enhance(flat, f_mid, f_out);
#endif
        report("flat image  xray_enhance == naive", f_out, r3);
    }

    /* ------------------------------------------------------------------ */
    printf("\n================================================================\n");
    if (n_fail == 0) {
        printf("ALL %d CHECKS PASSED -- the C++ is bit-exact with pipeline.py\n",
               n_pass);
        printf("\n");
        printf("What this does and does not mean:\n");
        printf("  It DOES mean the arithmetic is right, and that any later\n");
        printf("  mismatch on the board is about moving data, not about maths.\n");
        printf("  It does NOT mean the design is fast, small enough, or that\n");
        printf("  the pragmas work. C simulation ignores every pragma. Run\n");
        printf("  C synthesis next and read the II and utilisation numbers.\n");
    } else {
        printf("%d of %d checks FAILED\n", n_fail, n_pass + n_fail);
        printf("\n");
        printf("Work on the EARLIEST failing stage first and ignore the rest.\n");
        printf("One gray level of error out of stage 2 becomes about three out\n");
        printf("of stage 3, so a later failure is usually just an echo.\n");
    }
    printf("================================================================\n");

    return n_fail == 0 ? 0 : 1;
}
