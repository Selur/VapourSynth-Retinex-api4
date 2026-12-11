/*
* Retinex filter - VapourSynth plugin
* Copyright (C) 2014  mawen1250
*
* This program is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/


#ifndef KERNELS_H_
#define KERNELS_H_


// Kept free of inline code: the SIMD files include it with their own instruction set flags.


// The SIMD kernels work on double; float changes the results visibly.
typedef double FLType;


#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define RETINEX_X86
#elif defined(__aarch64__) || defined(_M_ARM64)
#define RETINEX_NEON
#endif


namespace retinex
{

// Values of the "opt" parameter; -1 picks the best supported one.
enum class Isa { C = 0, SSE2 = 1, AVX2 = 2, NEON = 3 };

typedef void (*GaussFunc)(FLType *output, const FLType *input, int height, int width, int stride,
    const FLType B, const FLType B1, const FLType B2, const FLType B3);
typedef void (*CombineFunc)(FLType *odata, const FLType *gauss, const FLType *idata, int height, int width, int stride);

// Steps of the combine per scale: odata holds no product yet (first scale) / take log(odata) / scount afterwards (last scale).
const int kFirstScale = 1;
const int kLastScale = 2;

// Columns per strip of the cache-blocked vertical pass; strip buffers hold height * kStripWidth values.
const int kStripWidth = 32;

// Horizontal filter of input into outputs[s] with coefficients coef[4*s .. 4*s+3] (B, B1, B2, B3), for s < n.
typedef void (*HorizontalMultiFunc)(FLType *const *outputs, const FLType *input, int n, const FLType *coef, int height, int width, int stride);

// Multi scale retinex of the horizontally filtered planes gauss[s]: vertical filter of each, the product of
// (gauss <= 0 ? 1 : idata / gauss + 1) over all scales, then odata = log(product) / n.
// minmax[0] and minmax[1] come in as start values and leave as the minimum and maximum of odata.
// gauss may be overwritten; strip is scratch space of height * kStripWidth values.
typedef void (*MsrFunc)(FLType *odata, FLType *const *gauss, const FLType *idata, FLType *strip, int n, const FLType *coef, int height, int width, int stride, FLType *minmax);

struct Kernels
{
    GaussFunc horizontal;
    GaussFunc vertical;
    CombineFunc combine;
    HorizontalMultiFunc horizontal_multi;
    MsrFunc msr;
};

bool selectIsa(int opt, Isa *isa);
const Kernels *getKernels(Isa isa);
const char *isaName(Isa isa);

extern const Kernels kernels_c;
#if defined(RETINEX_X86)
extern const Kernels kernels_sse2;
extern const Kernels kernels_avx2;
#elif defined(RETINEX_NEON)
extern const Kernels kernels_neon;
#endif

}


#endif
