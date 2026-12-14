/*
 * xray_enhance.h
 * --------------
 * The FPGA side of the project: the same three stages as pipeline.py, written
 * so Vitis HLS can turn them into hardware.
 *
 * WHAT TO PUT IN A VITIS HLS PROJECT
 * ---------------------------------------------------------------------------
 *   Design files :  xray_enhance.cpp
 *   Testbench    :  tb_xray_enhance.cpp
 *   Top function :  xray_enhance
 *   Header (auto):  xray_config.h   <- generated, do not edit
 *
 * BEFORE YOU SYNTHESISE, RUN C SIMULATION. It is free and it is the only step
 * that proves the hardware will produce the right pixels. Synthesis will
 * happily build you a fast, small, wrong circuit.
 *
 * THE INTERFACE, IN PLAIN TERMS
 * ---------------------------------------------------------------------------
 * The three stages are not one streaming chain, because the middle stage
 * cannot be. CLAHE has to look at a whole tile before it can decide how to
 * brighten the first pixel of that tile, so it must read the image twice:
 * once to count gray levels, once to remap them. A single-pass stream cannot
 * do that.
 *
 * So the design reads and writes external memory (the DDR on the PYNQ board):
 *
 *     xray_enhance(src, scratch, dst)
 *
 *        src      read only   the input X-ray            512*512 bytes
 *        scratch  read+write  working space              512*512 bytes
 *        dst      read+write  the finished image         512*512 bytes
 *
 * Internally it is three passes:
 *
 *        gaussian : src     -> dst          (stage 1)
 *        clahe    : dst     -> scratch      (stage 2, reads dst twice)
 *        unsharp  : scratch -> dst          (stage 3)
 *
 * The input is never written, so you can hand the same buffer to the board
 * again without reloading it.
 *
 * You also get the three stages as separate functions. They exist so the
 * testbench can check each one against its own golden file. Do NOT make all
 * four of them the top function in the same solution -- pick xray_enhance.
 *
 * WHY EVERY STAGE IS CHECKED SEPARATELY
 * ---------------------------------------------------------------------------
 * Stage 3 computes (roughly) 1.5*pixel - 0.5*blurred, and the blurred term
 * averages 25 neighbours. So one gray level of error coming out of stage 2
 * arrives at the output as about three. If you only compare the final image,
 * a stage-2 bug looks like a stage-3 bug and you will debug the wrong code.
 * Compare each stage against its own golden file.
 */

#ifndef XRAY_ENHANCE_H
#define XRAY_ENHANCE_H

#include "xray_config.h"

/* ------------------------------------------------------------------ stages */

/* Stage 1 -- 5x5 Gaussian blur, integer, edges replicated.
 * Matches pipeline.gaussian_hw(). */
void xray_gaussian(const pixel_t *src, pixel_t *dst);

/* Stage 2 -- CLAHE on a 4x4 grid of tiles, with bilinear blending between
 * neighbouring tile maps. Reads src twice. Matches pipeline.clahe_hw(). */
void xray_clahe(const pixel_t *src, pixel_t *dst);

/* Stage 3 -- unsharp mask. Blurs src internally with the same 5x5 kernel and
 * adds back a fraction of the difference. Matches pipeline.unsharp_hw(). */
void xray_unsharp(const pixel_t *src, pixel_t *dst);

/* ------------------------------------------------------------- top function
 * The one to set as "Top Function" in Vitis HLS. */
#ifdef XRAY_V3
/* v3 moves two pixels per memory transfer: element 2k is the low byte. */
typedef uint16_t pair_t;
void xray_enhance(const pair_t *src, pair_t *scratch, pair_t *dst);
#else
void xray_enhance(const pixel_t *src, pixel_t *scratch, pixel_t *dst);
#endif

/* --------------------------------------------------------------- utilities
 * Shared by the stages and re-checked by the testbench. Defined here as
 * inline so HLS can see through them and so there is exactly one copy of
 * each rounding rule in the whole project. */

/* Clamp to a valid pixel value. The Python reference clips after EVERY stage,
 * so the C++ must too. */
inline pixel_t clip_pixel(int v)
{
    if (v < 0)       return 0;
    if (v > MAX_VAL) return (pixel_t)MAX_VAL;
    return (pixel_t)v;
}

/* Clamp a coordinate to the image. This is what "replicate the edge pixel"
 * means: ask for row -2 and you get row 0. OpenCV calls it BORDER_REPLICATE;
 * numpy calls it mode="edge". They are the same thing. */
inline int clamp_coord(int v)
{
    if (v < 0)            return 0;
    if (v > IMG_SIZE - 1) return IMG_SIZE - 1;
    return v;
}

/* Clamp a tile index to the 4x4 grid. */
inline int clamp_tile(int t)
{
    if (t < 0)                 return 0;
    if (t > CLAHE_TILES - 1)   return CLAHE_TILES - 1;
    return t;
}

/* Round-and-shift for the Gaussian: (acc + 128) >> 8.
 *
 * acc is always >= 0 here (all 25 kernel weights are positive and pixels are
 * unsigned), so this one could use / 256 safely. It uses >> anyway, so that
 * every division in the project looks the same and none of them has to be
 * thought about twice. */
inline pixel_t gauss_round(int acc)
{
    return clip_pixel((acc + ROUND_GAUSS) >> GAUSS_SHIFT);
}

/* Round-and-shift for the CLAHE blend: (num + 8192) >> 14.
 *
 * `num` here is genuinely non-negative -- it is a sum of products of LUT values
 * (0..255) and blend weights (0..128), so there is no signed-shift hazard in
 * THIS function and >> or / would behave identically.
 *
 * THE HAZARD IS IN THE TILE INDEX, in xray_clahe, not here. Do not let the
 * reassuring comment above make you careless twenty lines further down:
 *
 *       tx0 = (x - 64) >> 7          CORRECT (floors, so negatives work)
 *       tx0 = (x - 64) /  128        WRONG   (truncates toward zero)
 *
 * (x - 64) is negative for the first 64 rows and columns, so getting it wrong
 * gives those pixels the wrong pair of tile LUTs. Measured:
 *
 *       output pixels changed : 23.256%
 *       maximum difference    : 41 gray levels
 *       where                 : the outer 64-pixel band only,
 *                               exactly 0.000% in the interior
 *
 * That is the easiest bug in the project to recognise by eye -- a 64-pixel
 * frame of wrong pixels around a perfect centre -- and one of the easiest to
 * write. It is also the opposite failure mode to unsharp_boost below: loud and
 * localised, rather than quiet and everywhere. */
inline pixel_t blend_round(int num)
{
    return clip_pixel((num + ROUND_BLEND) >> BLEND_SHIFT);
}

/* Round-and-shift for the unsharp boost: (K * detail + 8) >> 4.
 *
 * THE QUIET ONE. `detail` is original minus blurred, so it is negative wherever
 * the image gets darker -- which is a lot of the picture. On a negative value:
 *
 *       Python  (-24) >> 4  ==  -2     (rounds down, away from zero)
 *       C       (-24) /  16 ==  -1     (rounds toward zero)
 *
 * Write / here instead of >> and 17.5% of the output pixels come out one gray
 * level different from the golden reference. The image still looks completely
 * fine, which is what makes it such an expensive mistake: you will not see it,
 * you will only fail the bit-exactness check and not know why.
 *
 * That number is measured, and it decomposes exactly: 28.5% of pixels have a
 * negative numerator (everywhere the image gets darker), and 61.4% of those
 * are not an exact multiple of 16.  0.285 * 0.614 = 0.175.
 *
 * C++20 guarantees >> on a negative signed int is arithmetic (it floors).
 * Earlier standards left it implementation-defined, and every real compiler
 * including the one in Vitis HLS floors. The testbench proves it at startup
 * instead of taking that on faith. */
inline int unsharp_boost(int detail)
{
    return (UNSHARP_K * detail + ROUND_UNSHARP) >> UNSHARP_SHIFT;
}

#endif /* XRAY_ENHANCE_H */
