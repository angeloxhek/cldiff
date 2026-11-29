/*
 * CLDiff - Constantless Difference PRNG (v3.0)
 * Author: angeloxhek, 2026
 *
 * Description:
 *   A fast, single-header, constant-free pseudo-random number generator (PRNG)
 *   family for C and C++ supporting unsigned integer types (uint8_t .. uint64_t).
 *   Uses full-period Klimov-Shamir T-function transitions (| 5) combined with
 *   non-linear ARX mixing, bitwise Chi-like layers, and bijective odd modular
 *   multiplication without hardcoded magic constants or lookup tables.
 *
 * Variants & API:
 *   - cldiff(p, g) / cldiff_fast(p, g):
 *       2-word state lightweight scalar generator.
 *   - cldiffv2(p, g, w, x, out) / cldiffv2_fast(p, g, w, x, out):
 *       4-word state high-throughput SIMD block generator. Writes exactly
 *       CLDIFF_H_V2_BLOCK_SIZE (512) elements of type Ty into `out` per call
 *       using vectorized parallel ARX + Chi lanes and feed-forward state folding.
 *   - cldiffv3(p, g, w, x) / cldiffv3_fast(p, g, w, x):
 *       4-word state 5-round scalar generator utilizing constant-shift ARX,
 *       non-linear Chi mixing, and feed-forward state updates for maximum
 *       avalanche diffusion and state non-invertibility.
 *   - The `*_fast` variants omit NULL-pointer checks for maximum performance
 *     in hot loops.
 *
 * Statistical Quality:
 *   Tested with PractRand 0.94 (standard 64-bit folding) with zero anomalies:
 *   - V1 (cldiff)   : Passed up to 4 TB (2^42 bytes).
 *   - V2 (cldiffv2) : Passed up to 4 TB (2^42 bytes).
 *   - V3 (cldiffv3) : Passed up to 2 TB (2^41 bytes).
 *   All variants pass Strict Avalanche Criterion (SAC), Bit Independence
 *   Criterion (BIC), and NIST 64x64 Binary Matrix Rank tests from the first step.
 *
 * Language Support:
 *   - C++: Overloaded templates for unsigned integral types with compile-time
 *          512-element array size verification for cldiffv2.
 *   - C11: Type-generic macros (`cldiff`, `cldiffv2`, `cldiffv3`, etc.) via
 *          `_Generic` and `_Static_assert`.
 *   - C99: Explicit type-suffixed functions:
 *          cldiff[8|16|32|64],    cldiff_fast[8|16|32|64],
 *          cldiffv2_[8|16|32|64], cldiffv2_fast[8|16|32|64],
 *          cldiffv3_[8|16|32|64], cldiffv3_fast[8|16|32|64].
 *
 * Configuration Macros (define before including this file):
 *   - CLDIFF_H_NORESTRICT    : Disable pointer anti-aliasing (restrict) hints.
 *   - CLDIFF_H_NOFORCEINLINE : Disable forced function inlining.
 *   - CLDIFF_H_NOAVX512      : Limit cldiffv2 SIMD width to AVX/AVX2 (8 lanes).
 *   - CLDIFF_H_NOAVX         : Limit cldiffv2 SIMD width to SSE/SSE2 (4 lanes).
 *   - CLDIFF_H_NOSIMD        : Disable SIMD vectorization in cldiffv2 (1 lane).
 *
 * Quick Start (C++ / C11):
 *   #include "cldiff.h"
 *   #include <stdio.h>
 *
 *   int main(void) {
 *       uint64_t p = 0xdead, g = 0xcafe, w = 0xbeef, x = 0x1337;
 *       uint64_t block[CLDIFF_H_V2_BLOCK_SIZE];
 *
 *       uint64_t r1 = cldiff_fast(&p, &g);
 *       cldiffv2_fast(&p, &g, &w, &x, block);
 *       uint64_t r3 = cldiffv3_fast(&p, &g, &w, &x);
 *
 *       printf("%llu %llu %llu\n",
 *              (unsigned long long)r1,
 *              (unsigned long long)block[0],
 *              (unsigned long long)r3);
 *       return 0;
 *   }
 *
 * License (MIT):
 *   Permission is hereby granted, free of charge, to any person obtaining a copy
 *   of this software and associated documentation files (the "Software"), to deal
 *   in the Software without restriction, including without limitation the rights
 *   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *   copies of the Software, and to permit persons to whom the Software is
 *   furnished to do so, subject to the following conditions:
 *
 *   The above copyright notice and this permission notice shall be included in all
 *   copies or substantial portions of the Software.
 *
 *   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *   SOFTWARE.
 */

#ifndef CLDIFF_H_INCLUDED
#define CLDIFF_H_INCLUDED

#ifdef __cplusplus
#include <cstdint>
#include <cstddef>
#include <type_traits>
#else
#include <stdint.h>
#include <stddef.h>
#endif

#ifdef CLDIFF_H_NORESTRICT
#define CLDIFF_H_RESTRICT
#elif defined(_MSC_VER)
#define CLDIFF_H_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define CLDIFF_H_RESTRICT __restrict__
#else
#define CLDIFF_H_RESTRICT
#endif

#ifdef CLDIFF_H_NOFORCEINLINE
#define CLDIFF_H_FORCEINLINE inline
#elif defined(_MSC_VER)
#define CLDIFF_H_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define CLDIFF_H_FORCEINLINE __attribute__((always_inline)) inline
#else
#define CLDIFF_H_FORCEINLINE inline
#endif

#if defined(__cplusplus) && __cplusplus >= 201402L
#define CLDIFF_H_CONSTEXPR constexpr
#else
#define CLDIFF_H_CONSTEXPR
#endif

#if defined(__GNUC__) || defined(__clang__)
#define CLDIFF_H_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define CLDIFF_H_UNLIKELY(x) (x)
#endif

#define CLDIFF_H_V2_BLOCK_SIZE 512

#if defined(CLDIFF_H_NOSIMD)
#define CLDIFF_H_USE_AVX512 0
#define CLDIFF_H_USE_AVX 0
#define CLDIFF_H_USE_SSE2 0
#define CLDIFF_H_V2_LANES 1
#define CLDIFF_H_V2_ALIGN 8
#elif defined(CLDIFF_H_NOAVX)
#define CLDIFF_H_USE_AVX512 0
#define CLDIFF_H_USE_AVX 0
#define CLDIFF_H_USE_SSE2 1
#define CLDIFF_H_V2_LANES 4
#define CLDIFF_H_V2_ALIGN 16
#elif !defined(CLDIFF_H_NOAVX512) && (defined(__AVX512F__) || defined(__AVX512BW__) || defined(__AVX512VL__))
#define CLDIFF_H_USE_AVX512 1
#define CLDIFF_H_USE_AVX 1
#define CLDIFF_H_USE_SSE2 1
#define CLDIFF_H_V2_LANES 16
#define CLDIFF_H_V2_ALIGN 64
#else
#define CLDIFF_H_USE_AVX512 0
#define CLDIFF_H_USE_AVX 1
#define CLDIFF_H_USE_SSE2 1
#define CLDIFF_H_V2_LANES 8
#define CLDIFF_H_V2_ALIGN 32
#endif

#if defined(CLDIFF_H_NOSIMD)
#if defined(_MSC_VER)
#define CLDIFF_H_SIMD_LOOP __pragma(loop(no_vector))
#elif defined(__clang__)
#define CLDIFF_H_SIMD_LOOP _Pragma("clang loop vectorize(disable) interleave(disable)")
#elif defined(__GNUC__) && (__GNUC__ >= 8)
#define CLDIFF_H_SIMD_LOOP _Pragma("GCC novector")
#else
#define CLDIFF_H_SIMD_LOOP
#endif
#elif defined(_MSC_VER)
#define CLDIFF_H_SIMD_LOOP __pragma(loop(ivdep))
#elif defined(__clang__)
#define CLDIFF_H_SIMD_LOOP _Pragma("clang loop vectorize(enable)")
#elif defined(__GNUC__)
#define CLDIFF_H_SIMD_LOOP _Pragma("GCC ivdep")
#else
#define CLDIFF_H_SIMD_LOOP
#endif

#define CLDIFF_H_ROTL_C(TYPE, VAL, S, BITS) \
    ((TYPE)((((TYPE)(VAL)) << (S)) | (((TYPE)(VAL)) >> ((BITS) - (S)))))
#define CLDIFF_H_ROTR_C(TYPE, VAL, S, BITS) \
    ((TYPE)((((TYPE)(VAL)) >> (S)) | (((TYPE)(VAL)) << ((BITS) - (S)))))

#ifdef __cplusplus

namespace cldiff_detail {

    template <typename Ty>
    CLDIFF_H_CONSTEXPR CLDIFF_H_FORCEINLINE Ty rotr(Ty val, unsigned int shift) noexcept {
        constexpr unsigned int bits = sizeof(Ty) * 8;
        shift &= (bits - 1);
        return static_cast<Ty>((val >> shift) | (val << ((bits - shift) & (bits - 1))));
    }

    template <typename Ty>
    CLDIFF_H_CONSTEXPR CLDIFF_H_FORCEINLINE Ty rotl(Ty val, unsigned int shift) noexcept {
        constexpr unsigned int bits = sizeof(Ty) * 8;
        shift &= (bits - 1);
        return static_cast<Ty>((val << shift) | (val >> ((bits - shift) & (bits - 1))));
    }
}

template <
    typename Ty,
    size_t TyMask = sizeof(Ty) * 8 - 1,
    typename std::enable_if<std::is_integral<Ty>::value&& std::is_unsigned<Ty>::value, int>::type = 0
>
CLDIFF_H_CONSTEXPR CLDIFF_H_FORCEINLINE Ty cldiff_fast(Ty* CLDIFF_H_RESTRICT pp, Ty* CLDIFF_H_RESTRICT gp) noexcept {
    constexpr Ty c0 = Ty(0);
    constexpr Ty c1 = Ty(1);
    constexpr Ty c2 = Ty(2);
    constexpr Ty c3 = Ty(3);
    constexpr Ty c5 = Ty(5);
    constexpr Ty low_mask = static_cast<Ty>(Ty(0xF) & Ty(TyMask));
    constexpr unsigned int half_shift = static_cast<unsigned int>((TyMask >> 1) + 1);
    constexpr unsigned int shift_a = static_cast<unsigned int>(5 & TyMask);
    constexpr unsigned int shift_b = static_cast<unsigned int>(7 & TyMask);

    Ty p = static_cast<Ty>(*pp + (((*pp) * (*pp)) | c5));
    Ty g = *gp;

    Ty i = static_cast<Ty>(p ^ g);
    Ty j = static_cast<Ty>(cldiff_detail::rotr<Ty>(p, shift_b) ^ cldiff_detail::rotr<Ty>(g, shift_a));
    Ty k = static_cast<Ty>(cldiff_detail::rotl<Ty>(p, static_cast<unsigned int>((p & low_mask) | c1)) + cldiff_detail::rotl<Ty>(g, static_cast<unsigned int>(c3)));
    Ty t = static_cast<Ty>(((p ^ g) & low_mask) + c5);
    Ty u = static_cast<Ty>(cldiff_detail::rotr<Ty>(p, shift_a) ^ cldiff_detail::rotl<Ty>(g, shift_b) ^ i);

    auto step = [&](Ty n) noexcept {
        Ty u_rot = static_cast<Ty>(cldiff_detail::rotr<Ty>(u, static_cast<unsigned int>((t ^ k) & TyMask)) + n);
        Ty i_mid = static_cast<Ty>(i + j);
        Ty j_mid = static_cast<Ty>((j + k) ^ cldiff_detail::rotr<Ty>(i_mid, shift_b));
        k = static_cast<Ty>(((k + i_mid) + ((~j_mid ^ c2) | c1)) ^ n);
        i = static_cast<Ty>(i_mid ^ u_rot);
        j = static_cast<Ty>(j_mid ^ ~u_rot);
        u = static_cast<Ty>((u_rot + ((~i_mid ^ c2) | c1) + j_mid) ^ k);
        t = static_cast<Ty>(t ^ u);
        };

    step(static_cast<Ty>(j + k));
    step(static_cast<Ty>((t * t) + (j ^ p ^ u) - g));

    *pp = p;
    *gp = static_cast<Ty>(
        cldiff_detail::rotl<Ty>(
            static_cast<Ty>(cldiff_detail::rotl<Ty>(i, shift_a) ^ u ^ j),
            static_cast<unsigned int>((k >> shift_a) & TyMask)
        ) ^ (cldiff_detail::rotr<Ty>(g, shift_b) + (p ^ k))
        );

    Ty mask1 = static_cast<Ty>(c0 - ((g >> shift_a) & c1));
    Ty m1 = static_cast<Ty>((mask1 & ~p) | (~mask1 & (p - c1)));

    Ty mask2 = static_cast<Ty>(c0 - ((p >> shift_b) & c1));
    Ty m2 = static_cast<Ty>((mask2 & ~g) | (~mask2 & (g - c1)));

    Ty res = static_cast<Ty>((u + j) ^ cldiff_detail::rotr<Ty>(i, static_cast<unsigned int>((p ^ k) & TyMask)));
    res = static_cast<Ty>(res ^ (res >> half_shift));
    res = static_cast<Ty>(res * (((m1 ^ m2 ^ k) ^ c2) | c1));
    res = static_cast<Ty>(res ^ (res >> shift_b));
    res = static_cast<Ty>(res ^ (res >> half_shift));

    return res;
}

template <
    typename Ty,
    typename OutT,
    size_t TyMask = sizeof(Ty) * 8 - 1,
    typename std::enable_if<std::is_integral<Ty>::value&& std::is_unsigned<Ty>::value, int>::type = 0
>
CLDIFF_H_CONSTEXPR CLDIFF_H_FORCEINLINE void cldiffv2_fast(
    Ty* CLDIFF_H_RESTRICT pp,
    Ty* CLDIFF_H_RESTRICT gp,
    Ty* CLDIFF_H_RESTRICT wp,
    Ty* CLDIFF_H_RESTRICT xp,
    OutT&& out
) noexcept {
    using RawOutT = typename std::remove_reference<OutT>::type;
    static_assert(
        std::is_array<RawOutT>::value || std::is_pointer<RawOutT>::value,
        "cldiffv2: output argument must be a 512-element array or pointer."
        );
    static_assert(
        !std::is_array<RawOutT>::value || (std::extent<RawOutT>::value == CLDIFF_H_V2_BLOCK_SIZE),
        "cldiffv2: output array must have exactly 512 elements."
        );
    static_assert(
        !std::is_array<RawOutT>::value || (sizeof(RawOutT) == CLDIFF_H_V2_BLOCK_SIZE * sizeof(Ty)),
        "cldiffv2: output array byte size must be 512 * sizeof(Ty)."
        );
    static_assert(
        (CLDIFF_H_V2_BLOCK_SIZE % CLDIFF_H_V2_LANES) == 0,
        "cldiffv2: block size must be a multiple of SIMD lane count."
        );

    constexpr unsigned int bits = sizeof(Ty) * 8;
    constexpr Ty c1 = Ty(1);
    constexpr Ty c2 = Ty(2);
    constexpr Ty c3 = Ty(3);
    constexpr Ty c5 = Ty(5);
    constexpr Ty low_mask = static_cast<Ty>(Ty(0xF) & Ty(TyMask));
    constexpr unsigned int half_shift = static_cast<unsigned int>((TyMask >> 1) + 1);
    constexpr unsigned int q_shift = static_cast<unsigned int>((TyMask >> 2) + 1);
    constexpr unsigned int shift_a = static_cast<unsigned int>(5 & TyMask);
    constexpr unsigned int shift_b = static_cast<unsigned int>(7 & TyMask);
    constexpr unsigned int shift_c = static_cast<unsigned int>((half_shift - 1) & TyMask);
    constexpr unsigned int shift_d = static_cast<unsigned int>((q_shift + 3) & TyMask);

    Ty* CLDIFF_H_RESTRICT out_ptr = &out[0];

    Ty p0 = *pp;
    Ty g0 = *gp;
    Ty w0 = *wp;
    Ty x0 = *xp;

    Ty p = static_cast<Ty>(p0 + (((p0 * p0) | c5)));
    Ty w = static_cast<Ty>(w0 + (((w0 * w0) | c5)));
    Ty g = static_cast<Ty>((g0 + ((p0 ^ x0) | c1)) ^ cldiff_detail::rotl<Ty>(w, shift_a) ^ c3);
    Ty x = static_cast<Ty>((x0 + ((g0 ^ w0) | c5)) ^ cldiff_detail::rotr<Ty>(p, shift_b));

    Ty i0 = static_cast<Ty>((p ^ g) + (w ^ x));
    Ty j0 = static_cast<Ty>(cldiff_detail::rotr<Ty>(p, shift_b) ^ cldiff_detail::rotr<Ty>(g, shift_a) ^ cldiff_detail::rotl<Ty>(w, q_shift) ^ x);
    Ty k0 = static_cast<Ty>(cldiff_detail::rotl<Ty>(p ^ x, static_cast<unsigned int>(((p ^ w) & low_mask) | c1)) + cldiff_detail::rotl<Ty>(g ^ w, static_cast<unsigned int>(c3)));
    Ty t0 = static_cast<Ty>(((i0 ^ j0) & low_mask) + c5);
    Ty u0 = static_cast<Ty>(cldiff_detail::rotr<Ty>(p, shift_a) ^ cldiff_detail::rotl<Ty>(g, shift_b) ^ cldiff_detail::rotr<Ty>(w, shift_c) ^ i0);

    auto header_step = [&](Ty n) noexcept {
        Ty u_rot = static_cast<Ty>(cldiff_detail::rotr<Ty>(u0, static_cast<unsigned int>((t0 ^ k0) & TyMask)) + n);
        Ty i_mid = static_cast<Ty>(i0 + j0);
        Ty j_mid = static_cast<Ty>((j0 + k0) ^ cldiff_detail::rotr<Ty>(i_mid, shift_b));
        k0 = static_cast<Ty>(((k0 + i_mid) + ((~j_mid ^ c2) | c1)) ^ n);
        i0 = static_cast<Ty>(i_mid ^ u_rot);
        j0 = static_cast<Ty>(j_mid ^ ~u_rot);
        u0 = static_cast<Ty>((u_rot + ((~i_mid ^ c2) | c1) + j_mid) ^ k0);
        t0 = static_cast<Ty>(t0 ^ u0);
        };

    header_step(static_cast<Ty>((j0 + k0) ^ (w + x)));
    header_step(static_cast<Ty>((t0 * t0) + (j0 ^ p ^ u0) - (g ^ x)));

    Ty mix = static_cast<Ty>((u0 + j0) ^ cldiff_detail::rotr<Ty>(i0, static_cast<unsigned int>((p ^ k0 ^ x) & TyMask)));
    mix = static_cast<Ty>((mix ^ (mix >> half_shift)) * (((i0 ^ j0 ^ w ^ g) ^ c2) | c1));
    mix = static_cast<Ty>(mix ^ (mix >> shift_b));
    mix = static_cast<Ty>((mix ^ (mix >> half_shift)) * (((k0 ^ u0 ^ p ^ x) ^ c2) | c1));
    mix = static_cast<Ty>(mix ^ (mix >> half_shift));

    i0 = static_cast<Ty>(i0 ^ mix);
    j0 = static_cast<Ty>(j0 + cldiff_detail::rotl<Ty>(mix, q_shift));
    k0 = static_cast<Ty>(k0 ^ cldiff_detail::rotr<Ty>(mix, shift_a));
    u0 = static_cast<Ty>(u0 + cldiff_detail::rotl<Ty>(mix ^ t0, shift_c));

    alignas(CLDIFF_H_V2_ALIGN) Ty sp[CLDIFF_H_V2_LANES];
    alignas(CLDIFF_H_V2_ALIGN) Ty sg[CLDIFF_H_V2_LANES];
    alignas(CLDIFF_H_V2_ALIGN) Ty sw[CLDIFF_H_V2_LANES];
    alignas(CLDIFF_H_V2_ALIGN) Ty sx[CLDIFF_H_V2_LANES];

    CLDIFF_H_SIMD_LOOP
        for (size_t l = 0; l < CLDIFF_H_V2_LANES; ++l) {
            unsigned int sa = static_cast<unsigned int>(((l * 7) + 1) & TyMask);
            unsigned int sb = static_cast<unsigned int>(((l * 5) + 3) & TyMask);
            Ty lc = static_cast<Ty>((l + 1) * c5);
            Ty ml = static_cast<Ty>(((i0 + lc) * ((j0 ^ lc) | c5)) ^ cldiff_detail::rotl<Ty>(k0, sa));
            ml = static_cast<Ty>(ml ^ (ml >> half_shift));
            sp[l] = static_cast<Ty>(i0 ^ ml ^ cldiff_detail::rotr<Ty>(u0, sb));
            sg[l] = static_cast<Ty>(j0 + ml + cldiff_detail::rotl<Ty>(u0, sa));
            sw[l] = static_cast<Ty>((k0 ^ cldiff_detail::rotr<Ty>(ml, sb)) + lc);
            sx[l] = static_cast<Ty>((u0 ^ ml) + cldiff_detail::rotr<Ty>(j0, sa) + lc);
        }

    for (size_t blk = 0; blk < CLDIFF_H_V2_BLOCK_SIZE; blk += CLDIFF_H_V2_LANES) {
        Ty* CLDIFF_H_RESTRICT dst = out_ptr + blk;
        CLDIFF_H_SIMD_LOOP
            for (size_t l = 0; l < CLDIFF_H_V2_LANES; ++l) {
                Ty lp = sp[l];
                Ty lg = sg[l];
                Ty lw = sw[l];
                Ty lx = sx[l];

                lp = static_cast<Ty>(lp + lg);
                lw = static_cast<Ty>(lw + lx);
                lg = static_cast<Ty>(CLDIFF_H_ROTL_C(Ty, lg, shift_a, bits) ^ lw);
                lx = static_cast<Ty>(CLDIFF_H_ROTR_C(Ty, lx, shift_b, bits) ^ lp);

                Ty chi0 = static_cast<Ty>(~lg & lw);
                Ty chi1 = static_cast<Ty>(~lx & lp);

                lp = static_cast<Ty>((lp ^ chi0) + lw);
                lw = static_cast<Ty>((lw ^ chi1) + lg);
                lg = static_cast<Ty>(CLDIFF_H_ROTL_C(Ty, lg, q_shift, bits) + lp);
                lx = static_cast<Ty>(CLDIFF_H_ROTL_C(Ty, lx, shift_c, bits) ^ lw);

                sp[l] = lp;
                sg[l] = lg;
                sw[l] = lw;
                sx[l] = lx;

                Ty res = static_cast<Ty>((lp ^ lx) + CLDIFF_H_ROTR_C(Ty, lg ^ lw, shift_d, bits));
                res = static_cast<Ty>(res ^ (res >> half_shift));
                dst[l] = res;
            }
    }

    Ty fp = i0, fg = j0, fw = k0, fx = u0;
    for (size_t l = 0; l < CLDIFF_H_V2_LANES; ++l) {
        fp = static_cast<Ty>(fp ^ sp[l]);
        fg = static_cast<Ty>(fg + sg[l]);
        fw = static_cast<Ty>(fw ^ sw[l]);
        fx = static_cast<Ty>(fx + sx[l]);
    }

    *pp = static_cast<Ty>(p ^ fx ^ cldiff_detail::rotr<Ty>(fp, q_shift));
    *gp = static_cast<Ty>(g + fg + cldiff_detail::rotl<Ty>(fw, shift_a));
    *wp = static_cast<Ty>(w ^ fw ^ cldiff_detail::rotl<Ty>(fg, shift_c));
    *xp = static_cast<Ty>(x + fx + cldiff_detail::rotr<Ty>(fp, shift_b));
}

template <
    typename Ty,
    size_t TyMask = sizeof(Ty) * 8 - 1,
    size_t Rounds = 5,
    typename std::enable_if<std::is_integral<Ty>::value&& std::is_unsigned<Ty>::value, int>::type = 0
>
CLDIFF_H_CONSTEXPR CLDIFF_H_FORCEINLINE Ty cldiffv3_fast(
    Ty* CLDIFF_H_RESTRICT pp,
    Ty* CLDIFF_H_RESTRICT gp,
    Ty* CLDIFF_H_RESTRICT wp,
    Ty* CLDIFF_H_RESTRICT xp
) noexcept {
    constexpr Ty c1 = Ty(1);
    constexpr Ty c2 = Ty(2);
    constexpr Ty c3 = Ty(3);
    constexpr Ty c5 = Ty(5);

    constexpr unsigned int half_shift = static_cast<unsigned int>((TyMask >> 1) + 1);
    constexpr unsigned int q_shift = static_cast<unsigned int>((TyMask >> 2) + 1);
    constexpr unsigned int shift_a = static_cast<unsigned int>(5 & TyMask);
    constexpr unsigned int shift_b = static_cast<unsigned int>(7 & TyMask);
    constexpr unsigned int shift_c = static_cast<unsigned int>((half_shift - 1) & TyMask);
    constexpr unsigned int shift_d = static_cast<unsigned int>((q_shift + 3) & TyMask);

    Ty p0 = *pp;
    Ty g0 = *gp;
    Ty w0 = *wp;
    Ty x0 = *xp;

    Ty s0 = static_cast<Ty>(p0 + (((p0 * p0) | c5)));
    Ty s1 = static_cast<Ty>(g0 ^ cldiff_detail::rotl<Ty>(s0, shift_a) ^ c3);
    Ty s2 = static_cast<Ty>(w0 + ((s1 ^ x0) | c1));
    Ty s3 = static_cast<Ty>(x0 + (((s2 * s2) | c5)) ^ cldiff_detail::rotr<Ty>(p0, shift_b));

    for (size_t r = 1; r <= Rounds; ++r) {
        Ty rc = static_cast<Ty>(r);

        s0 = static_cast<Ty>(s0 + s1 + rc);
        s3 = cldiff_detail::rotl<Ty>(static_cast<Ty>(s3 ^ s0), half_shift);
        s2 = static_cast<Ty>(s2 + s3);
        s1 = cldiff_detail::rotl<Ty>(static_cast<Ty>(s1 ^ s2), shift_d);

        s0 = static_cast<Ty>(s0 + s1);
        s3 = cldiff_detail::rotl<Ty>(static_cast<Ty>(s3 ^ s0), q_shift);
        s2 = static_cast<Ty>(s2 + s3 + rc);
        s1 = cldiff_detail::rotl<Ty>(static_cast<Ty>(s1 ^ s2), shift_b);

        Ty t0 = static_cast<Ty>(s0 ^ ((~s1) & s2));
        Ty t1 = static_cast<Ty>(s1 ^ ((~s2) & s3));
        Ty t2 = static_cast<Ty>(s2 ^ ((~s3) & s0));
        Ty t3 = static_cast<Ty>(s3 ^ ((~s0) & s1));

        s0 = static_cast<Ty>(t0 + (((t2 * t2) | c5)));
        s1 = static_cast<Ty>(cldiff_detail::rotl<Ty>(t1, shift_c) ^ t3);
        s2 = static_cast<Ty>(t2 + (((t0 * t0) | c1)));
        s3 = static_cast<Ty>(cldiff_detail::rotr<Ty>(t3, shift_a) + t1);
    }

    *pp = static_cast<Ty>(s0 ^ p0 ^ cldiff_detail::rotr<Ty>(s2, q_shift));
    *gp = static_cast<Ty>(s1 + g0 + cldiff_detail::rotl<Ty>(s3, shift_a));
    *wp = static_cast<Ty>(s2 ^ w0 ^ cldiff_detail::rotl<Ty>(s0, shift_c));
    *xp = static_cast<Ty>(s3 + x0 + cldiff_detail::rotr<Ty>(s1, shift_b));

    Ty out_a = static_cast<Ty>((s0 + p0) ^ cldiff_detail::rotl<Ty>(static_cast<Ty>(s1 + g0), q_shift));
    Ty out_b = static_cast<Ty>((s2 ^ w0) + cldiff_detail::rotr<Ty>(static_cast<Ty>(s3 ^ x0), shift_d));

    Ty res = static_cast<Ty>(out_a ^ (out_b >> half_shift));
    res = static_cast<Ty>((res ^ (res >> half_shift)) * ((out_b ^ c2) | c1));
    res = static_cast<Ty>(res ^ cldiff_detail::rotl<Ty>(out_a, shift_c) ^ (res >> q_shift));
    res = static_cast<Ty>((res ^ (res >> half_shift)) * (((s1 ^ s3 ^ p0 ^ w0) ^ c2) | c1));
    res = static_cast<Ty>(res ^ (res >> half_shift));

    return res;
}

template <
    typename Ty,
    typename std::enable_if<std::is_integral<Ty>::value&& std::is_unsigned<Ty>::value, int>::type = 0
>
CLDIFF_H_CONSTEXPR CLDIFF_H_FORCEINLINE Ty cldiff(
    Ty* CLDIFF_H_RESTRICT pp,
    Ty* CLDIFF_H_RESTRICT gp
) noexcept {
    if (CLDIFF_H_UNLIKELY((!pp) | (!gp))) return 0;
    return cldiff_fast(pp, gp);
}

template <
    typename Ty,
    typename OutT,
    typename std::enable_if<std::is_integral<Ty>::value&& std::is_unsigned<Ty>::value, int>::type = 0
>
CLDIFF_H_CONSTEXPR CLDIFF_H_FORCEINLINE void cldiffv2(
    Ty* CLDIFF_H_RESTRICT pp,
    Ty* CLDIFF_H_RESTRICT gp,
    Ty* CLDIFF_H_RESTRICT wp,
    Ty* CLDIFF_H_RESTRICT xp,
    OutT&& out
) noexcept {
    if (!pp || !gp || !wp || !xp || !(&out[0])) return;
    cldiffv2_fast(pp, gp, wp, xp, static_cast<OutT&&>(out));
}

template <
    typename Ty,
    typename std::enable_if<std::is_integral<Ty>::value&& std::is_unsigned<Ty>::value, int>::type = 0
>
CLDIFF_H_CONSTEXPR CLDIFF_H_FORCEINLINE Ty cldiffv3(
    Ty* CLDIFF_H_RESTRICT pp,
    Ty* CLDIFF_H_RESTRICT gp,
    Ty* CLDIFF_H_RESTRICT wp,
    Ty* CLDIFF_H_RESTRICT xp
) noexcept {
    if (CLDIFF_H_UNLIKELY((!pp) | (!gp) | (!wp) | (!xp))) return 0;
    return cldiffv3_fast(pp, gp, wp, xp);
}

#else /* Pure C implementation */

#if defined(_MSC_VER)
#define CLDIFF_H_ALIGNED_V2 __declspec(align(CLDIFF_H_V2_ALIGN))
#elif defined(__GNUC__) || defined(__clang__)
#define CLDIFF_H_ALIGNED_V2 __attribute__((aligned(CLDIFF_H_V2_ALIGN)))
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define CLDIFF_H_ALIGNED_V2 _Alignas(CLDIFF_H_V2_ALIGN)
#else
#define CLDIFF_H_ALIGNED_V2
#endif

#define CLDIFF_STEP(SUFFIX, TYPE, MASK, N) do { \
        TYPE n_val = (TYPE)(N); \
        TYPE u_rot = (TYPE)(cldiff_rotr_##SUFFIX(u, (unsigned int)((t ^ k) & (MASK))) + n_val); \
        TYPE i_mid = (TYPE)(i + j); \
        TYPE j_mid = (TYPE)((j + k) ^ cldiff_rotr_##SUFFIX(i_mid, shift_b)); \
        k = (TYPE)(((k + i_mid) + ((~j_mid ^ c2) | c1)) ^ n_val); \
        i = (TYPE)(i_mid ^ u_rot); \
        j = (TYPE)(j_mid ^ ~u_rot); \
        u = (TYPE)((u_rot + ((~i_mid ^ c2) | c1) + j_mid) ^ k); \
        t = (TYPE)(t ^ u); \
    } while (0)

#define CLDIFF_DEFINE_FUNC(SUFFIX, TYPE, MASK) \
    static CLDIFF_H_FORCEINLINE TYPE cldiff_rotr_##SUFFIX(TYPE val, unsigned int shift) { \
        const unsigned int bits = sizeof(TYPE) * 8; \
        shift &= (bits - 1); \
        return (TYPE)((val >> shift) | (val << ((bits - shift) & (bits - 1)))); \
    } \
    static CLDIFF_H_FORCEINLINE TYPE cldiff_rotl_##SUFFIX(TYPE val, unsigned int shift) { \
        const unsigned int bits = sizeof(TYPE) * 8; \
        shift &= (bits - 1); \
        return (TYPE)((val << shift) | (val >> ((bits - shift) & (bits - 1)))); \
    } \
    static CLDIFF_H_FORCEINLINE TYPE cldiff_fast##SUFFIX(TYPE* CLDIFF_H_RESTRICT pp, TYPE* CLDIFF_H_RESTRICT gp) { \
        const TYPE c0 = (TYPE)0; \
        const TYPE c1 = (TYPE)1; \
        const TYPE c2 = (TYPE)2; \
        const TYPE c3 = (TYPE)3; \
        const TYPE c5 = (TYPE)5; \
        const TYPE low_mask = (TYPE)((TYPE)0xF & (TYPE)(MASK)); \
        const unsigned int half_shift = (unsigned int)(((MASK) >> 1) + 1); \
        const unsigned int shift_a = (unsigned int)(5 & (MASK)); \
        const unsigned int shift_b = (unsigned int)(7 & (MASK)); \
        TYPE p = (TYPE)(*pp + (((*pp) * (*pp)) | c5)); \
        TYPE g = *gp; \
        TYPE i = (TYPE)(p ^ g); \
        TYPE j = (TYPE)(cldiff_rotr_##SUFFIX(p, shift_b) ^ cldiff_rotr_##SUFFIX(g, shift_a)); \
        TYPE k = (TYPE)(cldiff_rotl_##SUFFIX(p, (unsigned int)((p & low_mask) | c1)) + cldiff_rotl_##SUFFIX(g, (unsigned int)c3)); \
        TYPE t = (TYPE)(((p ^ g) & low_mask) + c5); \
        TYPE u = (TYPE)(cldiff_rotr_##SUFFIX(p, shift_a) ^ cldiff_rotl_##SUFFIX(g, shift_b) ^ i); \
        CLDIFF_STEP(SUFFIX, TYPE, MASK, j + k); \
        CLDIFF_STEP(SUFFIX, TYPE, MASK, (t * t) + (j ^ p ^ u) - g); \
        *pp = p; \
        *gp = (TYPE)( \
            cldiff_rotl_##SUFFIX( \
                (TYPE)(cldiff_rotl_##SUFFIX(i, shift_a) ^ u ^ j), \
                (unsigned int)((k >> shift_a) & (MASK)) \
            ) ^ (cldiff_rotr_##SUFFIX(g, shift_b) + (p ^ k)) \
        ); \
        TYPE mask1 = (TYPE)(c0 - ((g >> shift_a) & c1)); \
        TYPE m1 = (TYPE)((mask1 & ~p) | (~mask1 & (p - c1))); \
        TYPE mask2 = (TYPE)(c0 - ((p >> shift_b) & c1)); \
        TYPE m2 = (TYPE)((mask2 & ~g) | (~mask2 & (g - c1))); \
        TYPE res = (TYPE)((u + j) ^ cldiff_rotr_##SUFFIX(i, (unsigned int)((p ^ k) & (MASK)))); \
        res = (TYPE)(res ^ (res >> half_shift)); \
        res = (TYPE)(res * (((m1 ^ m2 ^ k) ^ c2) | c1)); \
        res = (TYPE)(res ^ (res >> shift_b)); \
        res = (TYPE)(res ^ (res >> half_shift)); \
        return res; \
    } \
    static CLDIFF_H_FORCEINLINE TYPE cldiff##SUFFIX(TYPE* CLDIFF_H_RESTRICT pp, TYPE* CLDIFF_H_RESTRICT gp) { \
        if (CLDIFF_H_UNLIKELY((!pp) | (!gp))) return (TYPE)0; \
        return cldiff_fast##SUFFIX(pp, gp); \
    } \
    static CLDIFF_H_FORCEINLINE void cldiffv2_fast##SUFFIX( \
        TYPE* CLDIFF_H_RESTRICT pp, \
        TYPE* CLDIFF_H_RESTRICT gp, \
        TYPE* CLDIFF_H_RESTRICT wp, \
        TYPE* CLDIFF_H_RESTRICT xp, \
        TYPE* CLDIFF_H_RESTRICT out_ptr \
    ) { \
        const unsigned int bits = sizeof(TYPE) * 8; \
        const TYPE c1 = (TYPE)1; \
        const TYPE c2 = (TYPE)2; \
        const TYPE c3 = (TYPE)3; \
        const TYPE c5 = (TYPE)5; \
        const TYPE low_mask = (TYPE)((TYPE)0xF & (TYPE)(MASK)); \
        const unsigned int half_shift = (unsigned int)(((MASK) >> 1) + 1); \
        const unsigned int q_shift = (unsigned int)(((MASK) >> 2) + 1); \
        const unsigned int shift_a = (unsigned int)(5 & (MASK)); \
        const unsigned int shift_b = (unsigned int)(7 & (MASK)); \
        const unsigned int shift_c = (unsigned int)((half_shift - 1) & (MASK)); \
        const unsigned int shift_d = (unsigned int)((q_shift + 3) & (MASK)); \
        TYPE p0 = *pp; \
        TYPE g0 = *gp; \
        TYPE w0 = *wp; \
        TYPE x0 = *xp; \
        TYPE p = (TYPE)(p0 + (((p0 * p0) | c5))); \
        TYPE w = (TYPE)(w0 + (((w0 * w0) | c5))); \
        TYPE g = (TYPE)((g0 + ((p0 ^ x0) | c1)) ^ cldiff_rotl_##SUFFIX(w, shift_a) ^ c3); \
        TYPE x = (TYPE)((x0 + ((g0 ^ w0) | c5)) ^ cldiff_rotr_##SUFFIX(p, shift_b)); \
        TYPE i = (TYPE)((p ^ g) + (w ^ x)); \
        TYPE j = (TYPE)(cldiff_rotr_##SUFFIX(p, shift_b) ^ cldiff_rotr_##SUFFIX(g, shift_a) ^ cldiff_rotl_##SUFFIX(w, q_shift) ^ x); \
        TYPE k = (TYPE)(cldiff_rotl_##SUFFIX((TYPE)(p ^ x), (unsigned int)(((p ^ w) & low_mask) | c1)) + cldiff_rotl_##SUFFIX((TYPE)(g ^ w), (unsigned int)c3)); \
        TYPE t = (TYPE)(((i ^ j) & low_mask) + c5); \
        TYPE u = (TYPE)(cldiff_rotr_##SUFFIX(p, shift_a) ^ cldiff_rotl_##SUFFIX(g, shift_b) ^ cldiff_rotr_##SUFFIX(w, shift_c) ^ i); \
        CLDIFF_STEP(SUFFIX, TYPE, MASK, (j + k) ^ (w + x)); \
        CLDIFF_STEP(SUFFIX, TYPE, MASK, (t * t) + (j ^ p ^ u) - (g ^ x)); \
        TYPE mix = (TYPE)((u + j) ^ cldiff_rotr_##SUFFIX(i, (unsigned int)((p ^ k ^ x) & (MASK)))); \
        mix = (TYPE)((mix ^ (mix >> half_shift)) * (((i ^ j ^ w ^ g) ^ c2) | c1)); \
        mix = (TYPE)(mix ^ (mix >> shift_b)); \
        mix = (TYPE)((mix ^ (mix >> half_shift)) * (((k ^ u ^ p ^ x) ^ c2) | c1)); \
        mix = (TYPE)(mix ^ (mix >> half_shift)); \
        TYPE i0 = (TYPE)(i ^ mix); \
        TYPE j0 = (TYPE)(j + cldiff_rotl_##SUFFIX(mix, q_shift)); \
        TYPE k0 = (TYPE)(k ^ cldiff_rotr_##SUFFIX(mix, shift_a)); \
        TYPE u0 = (TYPE)(u + cldiff_rotl_##SUFFIX((TYPE)(mix ^ t), shift_c)); \
        CLDIFF_H_ALIGNED_V2 TYPE sp[CLDIFF_H_V2_LANES]; \
        CLDIFF_H_ALIGNED_V2 TYPE sg[CLDIFF_H_V2_LANES]; \
        CLDIFF_H_ALIGNED_V2 TYPE sw[CLDIFF_H_V2_LANES]; \
        CLDIFF_H_ALIGNED_V2 TYPE sx[CLDIFF_H_V2_LANES]; \
        CLDIFF_H_SIMD_LOOP \
        for (size_t l = 0; l < CLDIFF_H_V2_LANES; ++l) { \
            unsigned int sa = (unsigned int)(((l * 7) + 1) & (MASK)); \
            unsigned int sb = (unsigned int)(((l * 5) + 3) & (MASK)); \
            TYPE lc = (TYPE)((l + 1) * c5); \
            TYPE ml = (TYPE)(((i0 + lc) * ((j0 ^ lc) | c5)) ^ cldiff_rotl_##SUFFIX(k0, sa)); \
            ml = (TYPE)(ml ^ (ml >> half_shift)); \
            sp[l] = (TYPE)(i0 ^ ml ^ cldiff_rotr_##SUFFIX(u0, sb)); \
            sg[l] = (TYPE)(j0 + ml + cldiff_rotl_##SUFFIX(u0, sa)); \
            sw[l] = (TYPE)((k0 ^ cldiff_rotr_##SUFFIX(ml, sb)) + lc); \
            sx[l] = (TYPE)((u0 ^ ml) + cldiff_rotr_##SUFFIX(j0, sa) + lc); \
        } \
        for (size_t blk = 0; blk < CLDIFF_H_V2_BLOCK_SIZE; blk += CLDIFF_H_V2_LANES) { \
            TYPE* CLDIFF_H_RESTRICT dst = out_ptr + blk; \
            CLDIFF_H_SIMD_LOOP \
            for (size_t l = 0; l < CLDIFF_H_V2_LANES; ++l) { \
                TYPE lp = sp[l]; \
                TYPE lg = sg[l]; \
                TYPE lw = sw[l]; \
                TYPE lx = sx[l]; \
                lp = (TYPE)(lp + lg); \
                lw = (TYPE)(lw + lx); \
                lg = (TYPE)(CLDIFF_H_ROTL_C(TYPE, lg, shift_a, bits) ^ lw); \
                lx = (TYPE)(CLDIFF_H_ROTR_C(TYPE, lx, shift_b, bits) ^ lp); \
                TYPE chi0 = (TYPE)(~lg & lw); \
                TYPE chi1 = (TYPE)(~lx & lp); \
                lp = (TYPE)((lp ^ chi0) + lw); \
                lw = (TYPE)((lw ^ chi1) + lg); \
                lg = (TYPE)(CLDIFF_H_ROTL_C(TYPE, lg, q_shift, bits) + lp); \
                lx = (TYPE)(CLDIFF_H_ROTL_C(TYPE, lx, shift_c, bits) ^ lw); \
                sp[l] = lp; \
                sg[l] = lg; \
                sw[l] = lw; \
                sx[l] = lx; \
                TYPE res = (TYPE)((lp ^ lx) + CLDIFF_H_ROTR_C(TYPE, lg ^ lw, shift_d, bits)); \
                res = (TYPE)(res ^ (res >> half_shift)); \
                dst[l] = res; \
            } \
        } \
        TYPE fp = i0, fg = j0, fw = k0, fx = u0; \
        for (size_t l = 0; l < CLDIFF_H_V2_LANES; ++l) { \
            fp = (TYPE)(fp ^ sp[l]); \
            fg = (TYPE)(fg + sg[l]); \
            fw = (TYPE)(fw ^ sw[l]); \
            fx = (TYPE)(fx + sx[l]); \
        } \
        *pp = (TYPE)(p ^ fx ^ cldiff_rotr_##SUFFIX(fp, q_shift)); \
        *gp = (TYPE)(g + fg + cldiff_rotl_##SUFFIX(fw, shift_a)); \
        *wp = (TYPE)(w ^ fw ^ cldiff_rotl_##SUFFIX(fg, shift_c)); \
        *xp = (TYPE)(x + fx + cldiff_rotr_##SUFFIX(fp, shift_b)); \
    } \
    static CLDIFF_H_FORCEINLINE void cldiffv2_##SUFFIX( \
        TYPE* CLDIFF_H_RESTRICT pp, \
        TYPE* CLDIFF_H_RESTRICT gp, \
        TYPE* CLDIFF_H_RESTRICT wp, \
        TYPE* CLDIFF_H_RESTRICT xp, \
        TYPE* CLDIFF_H_RESTRICT out_ptr \
    ) { \
        if (!pp || !gp || !wp || !xp || !out_ptr) return; \
        cldiffv2_fast##SUFFIX(pp, gp, wp, xp, out_ptr); \
    } \
    static CLDIFF_H_FORCEINLINE TYPE cldiffv3_fast##SUFFIX( \
        TYPE* CLDIFF_H_RESTRICT pp, \
        TYPE* CLDIFF_H_RESTRICT gp, \
        TYPE* CLDIFF_H_RESTRICT wp, \
        TYPE* CLDIFF_H_RESTRICT xp \
    ) { \
        const TYPE c1 = (TYPE)1; \
        const TYPE c2 = (TYPE)2; \
        const TYPE c3 = (TYPE)3; \
        const TYPE c5 = (TYPE)5; \
        const unsigned int half_shift = (unsigned int)(((MASK) >> 1) + 1); \
        const unsigned int q_shift = (unsigned int)(((MASK) >> 2) + 1); \
        const unsigned int shift_a = (unsigned int)(5 & (MASK)); \
        const unsigned int shift_b = (unsigned int)(7 & (MASK)); \
        const unsigned int shift_c = (unsigned int)((half_shift - 1) & (MASK)); \
        const unsigned int shift_d = (unsigned int)((q_shift + 3) & (MASK)); \
        TYPE p0 = *pp; \
        TYPE g0 = *gp; \
        TYPE w0 = *wp; \
        TYPE x0 = *xp; \
        TYPE s0 = (TYPE)(p0 + (((p0 * p0) | c5))); \
        TYPE s1 = (TYPE)(g0 ^ cldiff_rotl_##SUFFIX(s0, shift_a) ^ c3); \
        TYPE s2 = (TYPE)(w0 + ((s1 ^ x0) | c1)); \
        TYPE s3 = (TYPE)(x0 + (((s2 * s2) | c5)) ^ cldiff_rotr_##SUFFIX(p0, shift_b)); \
        for (size_t r = 1; r <= 5; ++r) { \
            TYPE rc = (TYPE)r; \
            s0 = (TYPE)(s0 + s1 + rc); \
            s3 = cldiff_rotl_##SUFFIX((TYPE)(s3 ^ s0), half_shift); \
            s2 = (TYPE)(s2 + s3); \
            s1 = cldiff_rotl_##SUFFIX((TYPE)(s1 ^ s2), shift_d); \
            s0 = (TYPE)(s0 + s1); \
            s3 = cldiff_rotl_##SUFFIX((TYPE)(s3 ^ s0), q_shift); \
            s2 = (TYPE)(s2 + s3 + rc); \
            s1 = cldiff_rotl_##SUFFIX((TYPE)(s1 ^ s2), shift_b); \
            TYPE t0 = (TYPE)(s0 ^ ((~s1) & s2)); \
            TYPE t1 = (TYPE)(s1 ^ ((~s2) & s3)); \
            TYPE t2 = (TYPE)(s2 ^ ((~s3) & s0)); \
            TYPE t3 = (TYPE)(s3 ^ ((~s0) & s1)); \
            s0 = (TYPE)(t0 + (((t2 * t2) | c5))); \
            s1 = (TYPE)(cldiff_rotl_##SUFFIX(t1, shift_c) ^ t3); \
            s2 = (TYPE)(t2 + (((t0 * t0) | c1))); \
            s3 = (TYPE)(cldiff_rotr_##SUFFIX(t3, shift_a) + t1); \
        } \
        *pp = (TYPE)(s0 ^ p0 ^ cldiff_rotr_##SUFFIX(s2, q_shift)); \
        *gp = (TYPE)(s1 + g0 + cldiff_rotl_##SUFFIX(s3, shift_a)); \
        *wp = (TYPE)(s2 ^ w0 ^ cldiff_rotl_##SUFFIX(s0, shift_c)); \
        *xp = (TYPE)(s3 + x0 + cldiff_rotr_##SUFFIX(s1, shift_b)); \
        TYPE out_a = (TYPE)((s0 + p0) ^ cldiff_rotl_##SUFFIX((TYPE)(s1 + g0), q_shift)); \
        TYPE out_b = (TYPE)((s2 ^ w0) + cldiff_rotr_##SUFFIX((TYPE)(s3 ^ x0), shift_d)); \
        TYPE res = (TYPE)(out_a ^ (out_b >> half_shift)); \
        res = (TYPE)((res ^ (res >> half_shift)) * ((out_b ^ c2) | c1)); \
        res = (TYPE)(res ^ cldiff_rotl_##SUFFIX(out_a, shift_c) ^ (res >> q_shift)); \
        res = (TYPE)((res ^ (res >> half_shift)) * (((s1 ^ s3 ^ p0 ^ w0) ^ c2) | c1)); \
        res = (TYPE)(res ^ (res >> half_shift)); \
        return res; \
    } \
    static CLDIFF_H_FORCEINLINE TYPE cldiffv3_##SUFFIX( \
        TYPE* CLDIFF_H_RESTRICT pp, \
        TYPE* CLDIFF_H_RESTRICT gp, \
        TYPE* CLDIFF_H_RESTRICT wp, \
        TYPE* CLDIFF_H_RESTRICT xp \
    ) { \
        if (CLDIFF_H_UNLIKELY((!pp) | (!gp) | (!wp) | (!xp))) return (TYPE)0; \
        return cldiffv3_fast##SUFFIX(pp, gp, wp, xp); \
    }

CLDIFF_DEFINE_FUNC(8, uint8_t, 7)
CLDIFF_DEFINE_FUNC(16, uint16_t, 15)
CLDIFF_DEFINE_FUNC(32, uint32_t, 31)
CLDIFF_DEFINE_FUNC(64, uint64_t, 63)

#undef CLDIFF_DEFINE_FUNC
#undef CLDIFF_STEP
#undef CLDIFF_H_ALIGNED_V2

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define cldiff_fast(pp, gp) _Generic((*(pp)), \
        uint8_t:  cldiff_fast8, \
        uint16_t: cldiff_fast16, \
        uint32_t: cldiff_fast32, \
        uint64_t: cldiff_fast64 \
    )((pp), (gp))

#define cldiff(pp, gp) _Generic((*(pp)), \
        uint8_t:  cldiff8, \
        uint16_t: cldiff16, \
        uint32_t: cldiff32, \
        uint64_t: cldiff64 \
    )((pp), (gp))

#define cldiffv2_fast(pp, gp, wp, xp, out) do { \
        _Static_assert( \
            sizeof(out) == sizeof(&(out)[0]) || sizeof(out) == CLDIFF_H_V2_BLOCK_SIZE * sizeof((out)[0]), \
            "cldiffv2: output array must have exactly 512 elements." \
        ); \
        _Generic((*(pp)), \
            uint8_t:  cldiffv2_fast8, \
            uint16_t: cldiffv2_fast16, \
            uint32_t: cldiffv2_fast32, \
            uint64_t: cldiffv2_fast64 \
        )((pp), (gp), (wp), (xp), &(out)[0]); \
    } while (0)

#define cldiffv2(pp, gp, wp, xp, out) do { \
        _Static_assert( \
            sizeof(out) == sizeof(&(out)[0]) || sizeof(out) == CLDIFF_H_V2_BLOCK_SIZE * sizeof((out)[0]), \
            "cldiffv2: output array must have exactly 512 elements." \
        ); \
        _Generic((*(pp)), \
            uint8_t:  cldiffv2_8, \
            uint16_t: cldiffv2_16, \
            uint32_t: cldiffv2_32, \
            uint64_t: cldiffv2_64 \
        )((pp), (gp), (wp), (xp), &(out)[0]); \
    } while (0)

#define cldiffv3_fast(pp, gp, wp, xp) _Generic((*(pp)), \
        uint8_t:  cldiffv3_fast8, \
        uint16_t: cldiffv3_fast16, \
        uint32_t: cldiffv3_fast32, \
        uint64_t: cldiffv3_fast64 \
    )((pp), (gp), (wp), (xp))

#define cldiffv3(pp, gp, wp, xp) _Generic((*(pp)), \
        uint8_t:  cldiffv3_8, \
        uint16_t: cldiffv3_16, \
        uint32_t: cldiffv3_32, \
        uint64_t: cldiffv3_64 \
    )((pp), (gp), (wp), (xp))
#endif

#endif

#undef CLDIFF_H_ROTR_C
#undef CLDIFF_H_ROTL_C
#undef CLDIFF_H_SIMD_LOOP
#undef CLDIFF_H_V2_ALIGN
#undef CLDIFF_H_V2_LANES
#undef CLDIFF_H_USE_SSE2
#undef CLDIFF_H_USE_AVX
#undef CLDIFF_H_USE_AVX512
#undef CLDIFF_H_UNLIKELY
#undef CLDIFF_H_CONSTEXPR
#undef CLDIFF_H_FORCEINLINE
#undef CLDIFF_H_RESTRICT
#endif