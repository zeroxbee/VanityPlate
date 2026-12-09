// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: ed25519 field and point arithmetic (GPU), for Monero and Solana.
// Curve: -x^2 + y^2 = 1 + d*x^2*y^2 over p = 2^255 - 19 (RFC 8032), base point
// B = (x, 4/5) with x even, prime order l = 2^252 + 27742317777372353535851937790883648493.
// Written from the specifications (RFC 8032; Hisil-Wong-Carter-Dawson extended
// coordinates). Tested against a Python reference and the RFC 8032 test vectors.
// ============================================================================
#pragma once
#include <cstdint>
#include "field_ptx.cuh"       // vanity_ed_mul / vanity_ed_sqr (used on sm_120+, see fe_mul below)

namespace ed {

// Field element: 4 x 64-bit little-endian limbs, any value < 2^256 (only
// fe_canon gives the unique representative < p).
struct fe { uint64_t v[4]; };
// Point in extended coordinates: x = X/Z, y = Y/Z, x*y = T/Z.
struct ge { fe X, Y, Z, T; };

static __device__ __constant__ fe ED_D  = {{ 0x75EB4DCA135978A3ull, 0x00700A4D4141D8ABull, 0x8CC740797779E898ull, 0x52036CEE2B6FFE73ull }};
static __device__ __constant__ fe ED_2D = {{ 0xEBD69B9426B2F159ull, 0x00E0149A8283B156ull, 0x198E80F2EEF3D130ull, 0x2406D9DC56DFFCE7ull }};
static __device__ __constant__ fe ED_BX = {{ 0xC9562D608F25D51Aull, 0x692CC7609525A7B2ull, 0xC0A4E231FDD6DC5Cull, 0x216936D3CD6E53FEull }};
static __device__ __constant__ fe ED_BY = {{ 0x6666666666666658ull, 0x6666666666666666ull, 0x6666666666666666ull, 0x6666666666666666ull }};

// No 128-bit integers: on Windows nvcc's __int128 isn't a real 128-bit type
// (carries vanished), so products use __umul64hi and carries are explicit.

// s = a + b + carry_in (0/1); carry = carry out (0/1)
__device__ __forceinline__ uint64_t adc(uint64_t a, uint64_t b, uint64_t& carry) {
    const uint64_t s1 = a + b;
    const uint64_t c1 = s1 < a;
    const uint64_t s2 = s1 + carry;
    carry = c1 | (s2 < s1);
    return s2;
}

// d = a - b - borrow_in (0/1); borrow = borrow out (0/1)
__device__ __forceinline__ uint64_t sbb(uint64_t a, uint64_t b, uint64_t& borrow) {
    const uint64_t d1 = a - b;
    const uint64_t b1 = a < b;
    const uint64_t d2 = d1 - borrow;
    borrow = b1 | (d1 < borrow);
    return d2;
}

// (hi:lo) = t + a * b + c, which always fits in 128 bits; returns lo, sets c = hi.
__device__ __forceinline__ uint64_t mac(uint64_t t, uint64_t a, uint64_t b, uint64_t& c) {
    const uint64_t lo = a * b, hi = __umul64hi(a, b);
    uint64_t s = t + lo;
    uint64_t k = s < lo;
    const uint64_t s2 = s + c;
    k += s2 < s;
    c = hi + k;
    return s2;
}

// 2^256 = 2 * p + 38, so 2^256 == 38 (mod p), and 2^255 == 19 (mod p).
//
// fe_add, fe_sub and the reduction after a multiplication work on 8 x 32-bit
// words with the GPU's carry flags (add.cc / addc, mad.lo.cc / madc.hi.cc):
// the 64-bit compare-carries they replace (ISETP + SEL per limb) shared the
// FMA pipe with the multiplies and were about a third of the ed25519 kernels.

__device__ __forceinline__ void fe_split(uint32_t w[8], const fe& a) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) { w[2 * i] = (uint32_t)a.v[i]; w[2 * i + 1] = (uint32_t)(a.v[i] >> 32); }
}
__device__ __forceinline__ void fe_join(fe& r, const uint32_t w[8]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) r.v[i] = ((uint64_t)w[2 * i + 1] << 32) | w[2 * i];
}

// w += k (k small), carried through all 8 words; the caller guarantees no carry out.
#define ED_ADD_SMALL(w, k) \
    asm("add.cc.u32 %0, %0, %8; addc.cc.u32 %1, %1, 0; addc.cc.u32 %2, %2, 0; addc.cc.u32 %3, %3, 0;" \
        "addc.cc.u32 %4, %4, 0; addc.cc.u32 %5, %5, 0; addc.cc.u32 %6, %6, 0; addc.u32 %7, %7, 0;" \
        : "+r"(w[0]), "+r"(w[1]), "+r"(w[2]), "+r"(w[3]), "+r"(w[4]), "+r"(w[5]), "+r"(w[6]), "+r"(w[7]) : "r"(k))

// Fold the bits from 255 up (c = the word above w[7]): 2^255 == 19, so
// w = (w mod 2^255) + 19 * (w >> 255). Result < 2^255 + 19 * 2 * (c + 1).
__device__ __forceinline__ void fe_fold255(uint32_t w[8], uint32_t c) {
    const uint32_t k = 19u * ((c << 1) | (w[7] >> 31));
    w[7] &= 0x7FFFFFFFu;
    ED_ADD_SMALL(w, k);
}

__device__ __forceinline__ void fe_add(fe& r, const fe& a, const fe& b) {
    uint32_t x[8], y[8], c;
    fe_split(x, a); fe_split(y, b);
    asm("add.cc.u32 %0, %0, %9; addc.cc.u32 %1, %1, %10; addc.cc.u32 %2, %2, %11; addc.cc.u32 %3, %3, %12;"
        "addc.cc.u32 %4, %4, %13; addc.cc.u32 %5, %5, %14; addc.cc.u32 %6, %6, %15; addc.cc.u32 %7, %7, %16;"
        "addc.u32 %8, 0, 0;"
        : "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), "=r"(c)
        : "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]));
    fe_fold255(x, c);                                    // < 2^255 + 57
    fe_join(r, x);
}

__device__ __forceinline__ void fe_sub(fe& r, const fe& a, const fe& b) {
    uint32_t x[8], y[8], br;
    fe_split(x, a); fe_split(y, b);
    asm("sub.cc.u32 %0, %0, %9; subc.cc.u32 %1, %1, %10; subc.cc.u32 %2, %2, %11; subc.cc.u32 %3, %3, %12;"
        "subc.cc.u32 %4, %4, %13; subc.cc.u32 %5, %5, %14; subc.cc.u32 %6, %6, %15; subc.cc.u32 %7, %7, %16;"
        "subc.u32 %8, 0, 0;"
        : "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), "=r"(br)
        : "r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]), "r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]));
    // Borrow (br = all ones): x = a - b + 2^256 == a - b + 38, so subtract 38;
    // if that wraps too, x was < 38 and is now near 2^256: subtract 38 once more.
    const uint32_t k = br & 38u;
    asm("sub.cc.u32 %0, %0, %9; subc.cc.u32 %1, %1, 0; subc.cc.u32 %2, %2, 0; subc.cc.u32 %3, %3, 0;"
        "subc.cc.u32 %4, %4, 0; subc.cc.u32 %5, %5, 0; subc.cc.u32 %6, %6, 0; subc.cc.u32 %7, %7, 0;"
        "subc.u32 %8, 0, 0;"
        : "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), "=r"(br)
        : "r"(k));
    x[0] -= br & 38u;
    fe_join(r, x);
}

// r = t mod-ish p for a 512-bit t in 16 x 32-bit words: t_lo + 38 * t_hi in two
// carry chains (low and high halves of the 38 * t_hi[i] products), then the
// bits from 255 up are folded with 19. Result < 2^255 + 1501.
__device__ __forceinline__ void fe_reduce32(fe& r, const uint32_t t[16]) {
    uint32_t o[8], c;
    asm("mad.lo.cc.u32 %0, %9, 38, %17; madc.lo.cc.u32 %1, %10, 38, %18; madc.lo.cc.u32 %2, %11, 38, %19;"
        "madc.lo.cc.u32 %3, %12, 38, %20; madc.lo.cc.u32 %4, %13, 38, %21; madc.lo.cc.u32 %5, %14, 38, %22;"
        "madc.lo.cc.u32 %6, %15, 38, %23; madc.lo.cc.u32 %7, %16, 38, %24; addc.u32 %8, 0, 0;"
        "mad.hi.cc.u32 %1, %9, 38, %1; madc.hi.cc.u32 %2, %10, 38, %2; madc.hi.cc.u32 %3, %11, 38, %3;"
        "madc.hi.cc.u32 %4, %12, 38, %4; madc.hi.cc.u32 %5, %13, 38, %5; madc.hi.cc.u32 %6, %14, 38, %6;"
        "madc.hi.cc.u32 %7, %15, 38, %7; madc.hi.u32 %8, %16, 38, %8;"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]), "=r"(o[4]), "=r"(o[5]), "=r"(o[6]), "=r"(o[7]), "=r"(c)
        : "r"(t[8]), "r"(t[9]), "r"(t[10]), "r"(t[11]), "r"(t[12]), "r"(t[13]), "r"(t[14]), "r"(t[15]),
          "r"(t[0]), "r"(t[1]), "r"(t[2]), "r"(t[3]), "r"(t[4]), "r"(t[5]), "r"(t[6]), "r"(t[7]));
    fe_fold255(o, c);                                    // c <= 38 + 1
    fe_join(r, o);
}

// r = (lo + 38 * hi) mod-ish p for a 512-bit t (8 x 64-bit limbs): two folds.
__device__ __forceinline__ void fe_reduce512(fe& r, const uint64_t t[8]) {
    uint64_t o[4], c = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = mac(t[i], t[i + 4], 38u, c);
    uint64_t c2 = 0;                                     // c <= 38 here
    o[0] = adc(o[0], 38u * c, c2);
    #pragma unroll
    for (int i = 1; i < 4; ++i) o[i] = adc(o[i], 0, c2);
    o[0] += 38u * c2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) r.v[i] = o[i];
}

// 64-bit schoolbook alternative (build with -DED_FE64).
__device__ __forceinline__ void fe_mul64(fe& r, const fe& a, const fe& b) {
    uint64_t t[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint64_t c = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) t[i + j] = mac(t[i + j], a.v[i], b.v[j], c);
        t[i + 4] = c;
    }
    fe_reduce512(r, t);
}

// 32-bit Comba products with the GPU's native carry flags (the idea of
// UltrafastSecp256k1's "hybrid" field code; reimplemented for 2^255 - 19):
// each 32 x 32 partial product is mad.lo.cc + madc.hi.cc + addc into a
// 3-word column accumulator (r0, r1, r2). Each asm block is self-contained,
// so no carry flag lives across statements.
#define ED_MAC(i, j) \
    asm("mad.lo.cc.u32 %0, %3, %4, %0; madc.hi.cc.u32 %1, %3, %4, %1; addc.u32 %2, %2, 0;" \
        : "+r"(r0), "+r"(r1), "+r"(r2) : "r"(x[i]), "r"(y[j]))

__device__ __forceinline__ void fe_mul32(fe& r, const fe& a, const fe& b) {
    uint32_t x[8], y[8], t[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = (uint32_t)a.v[i]; x[2 * i + 1] = (uint32_t)(a.v[i] >> 32);
        y[2 * i] = (uint32_t)b.v[i]; y[2 * i + 1] = (uint32_t)(b.v[i] >> 32);
    }
    uint32_t r0 = 0, r1 = 0, r2 = 0;
    ED_MAC(0, 0);
    t[0] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 1);
    ED_MAC(1, 0);
    t[1] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 2);
    ED_MAC(1, 1);
    ED_MAC(2, 0);
    t[2] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 3);
    ED_MAC(1, 2);
    ED_MAC(2, 1);
    ED_MAC(3, 0);
    t[3] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 4);
    ED_MAC(1, 3);
    ED_MAC(2, 2);
    ED_MAC(3, 1);
    ED_MAC(4, 0);
    t[4] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 5);
    ED_MAC(1, 4);
    ED_MAC(2, 3);
    ED_MAC(3, 2);
    ED_MAC(4, 1);
    ED_MAC(5, 0);
    t[5] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 6);
    ED_MAC(1, 5);
    ED_MAC(2, 4);
    ED_MAC(3, 3);
    ED_MAC(4, 2);
    ED_MAC(5, 1);
    ED_MAC(6, 0);
    t[6] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 7);
    ED_MAC(1, 6);
    ED_MAC(2, 5);
    ED_MAC(3, 4);
    ED_MAC(4, 3);
    ED_MAC(5, 2);
    ED_MAC(6, 1);
    ED_MAC(7, 0);
    t[7] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(1, 7);
    ED_MAC(2, 6);
    ED_MAC(3, 5);
    ED_MAC(4, 4);
    ED_MAC(5, 3);
    ED_MAC(6, 2);
    ED_MAC(7, 1);
    t[8] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(2, 7);
    ED_MAC(3, 6);
    ED_MAC(4, 5);
    ED_MAC(5, 4);
    ED_MAC(6, 3);
    ED_MAC(7, 2);
    t[9] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(3, 7);
    ED_MAC(4, 6);
    ED_MAC(5, 5);
    ED_MAC(6, 4);
    ED_MAC(7, 3);
    t[10] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(4, 7);
    ED_MAC(5, 6);
    ED_MAC(6, 5);
    ED_MAC(7, 4);
    t[11] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(5, 7);
    ED_MAC(6, 6);
    ED_MAC(7, 5);
    t[12] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(6, 7);
    ED_MAC(7, 6);
    t[13] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(7, 7);
    t[14] = r0; r0 = r1; r1 = r2; r2 = 0;
    t[15] = r0;
    fe_reduce32(r, t);
}

// Square: each off-diagonal product once (28 instead of 56), double the
// whole 512-bit sum with funnel shifts, then add the 8 diagonal squares.
__device__ __forceinline__ void fe_sqr32(fe& r, const fe& a) {
    uint32_t x[8], t[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { x[2 * i] = (uint32_t)a.v[i]; x[2 * i + 1] = (uint32_t)(a.v[i] >> 32); }
    const uint32_t* y = x;
    uint32_t r0 = 0, r1 = 0, r2 = 0;
    t[0] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 1);
    t[1] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 2);
    t[2] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 3);
    ED_MAC(1, 2);
    t[3] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 4);
    ED_MAC(1, 3);
    t[4] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 5);
    ED_MAC(1, 4);
    ED_MAC(2, 3);
    t[5] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 6);
    ED_MAC(1, 5);
    ED_MAC(2, 4);
    t[6] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(0, 7);
    ED_MAC(1, 6);
    ED_MAC(2, 5);
    ED_MAC(3, 4);
    t[7] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(1, 7);
    ED_MAC(2, 6);
    ED_MAC(3, 5);
    t[8] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(2, 7);
    ED_MAC(3, 6);
    ED_MAC(4, 5);
    t[9] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(3, 7);
    ED_MAC(4, 6);
    t[10] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(4, 7);
    ED_MAC(5, 6);
    t[11] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(5, 7);
    t[12] = r0; r0 = r1; r1 = r2; r2 = 0;
    ED_MAC(6, 7);
    t[13] = r0; r0 = r1; r1 = r2; r2 = 0;
    t[14] = r0; r0 = r1; r1 = r2; r2 = 0;
    t[15] = r0;
    // t = 2 * off-diagonal sum (< 2^511, so the doubling fits)
    #pragma unroll
    for (int i = 15; i > 0; --i) t[i] = __funnelshift_l(t[i - 1], t[i], 1);
    t[0] <<= 1;
    // + diagonal squares x[i]^2 at word 2i, one 16-word carry chain
    asm("mad.lo.cc.u32 %0, %16, %16, %0; madc.hi.cc.u32 %1, %16, %16, %1;"
        "madc.lo.cc.u32 %2, %17, %17, %2; madc.hi.cc.u32 %3, %17, %17, %3;"
        "madc.lo.cc.u32 %4, %18, %18, %4; madc.hi.cc.u32 %5, %18, %18, %5;"
        "madc.lo.cc.u32 %6, %19, %19, %6; madc.hi.cc.u32 %7, %19, %19, %7;"
        "madc.lo.cc.u32 %8, %20, %20, %8; madc.hi.cc.u32 %9, %20, %20, %9;"
        "madc.lo.cc.u32 %10, %21, %21, %10; madc.hi.cc.u32 %11, %21, %21, %11;"
        "madc.lo.cc.u32 %12, %22, %22, %12; madc.hi.cc.u32 %13, %22, %22, %13;"
        "madc.lo.cc.u32 %14, %23, %23, %14; madc.hi.u32 %15, %23, %23, %15;"
        : "+r"(t[0]), "+r"(t[1]), "+r"(t[2]), "+r"(t[3]), "+r"(t[4]), "+r"(t[5]), "+r"(t[6]), "+r"(t[7]),
          "+r"(t[8]), "+r"(t[9]), "+r"(t[10]), "+r"(t[11]), "+r"(t[12]), "+r"(t[13]), "+r"(t[14]), "+r"(t[15])
        : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(x[4]), "r"(x[5]), "r"(x[6]), "r"(x[7]));
    fe_reduce32(r, t);
}
#undef ED_MAC

#ifdef ED_FE64
__device__ __forceinline__ void fe_mul(fe& r, const fe& a, const fe& b) { fe_mul64(r, a, b); }
__device__ __forceinline__ void fe_sqr(fe& r, const fe& a) { fe_mul64(r, a, a); }
#elif !defined(ED_NO_PTX) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// sm_120+: field_ptx.cuh's version (same results bit for bit, products laid out so
// ptxas fuses each into one wide multiply-add). -DED_NO_PTX for A/B runs.
__device__ __forceinline__ void fe_mul(fe& r, const fe& a, const fe& b) { vanity_ed_mul(a.v, b.v, r.v); }
__device__ __forceinline__ void fe_sqr(fe& r, const fe& a) { vanity_ed_sqr(a.v, r.v); }
#else
__device__ __forceinline__ void fe_mul(fe& r, const fe& a, const fe& b) { fe_mul32(r, a, b); }
__device__ __forceinline__ void fe_sqr(fe& r, const fe& a) { fe_sqr32(r, a); }
#endif

__device__ __forceinline__ void fe_sqr_n(fe& r, const fe& a, int n) {
    fe_sqr(r, a);
    for (int i = 1; i < n; ++i) fe_sqr(r, r);
}

// r = a^(p-2) = a^-1 (a != 0), the ref10 addition chain: 254 squarings, 11 multiplications.
static __device__ __noinline__ void fe_inv(fe& r, const fe& a) {
    fe z2, z9, z11, t, z5, z10, z20, z50, z100;
    fe_sqr(z2, a);                                       // 2
    fe_sqr_n(t, z2, 2);                                  // 8
    fe_mul(z9, t, a);                                    // 9
    fe_mul(z11, z9, z2);                                 // 11
    fe_sqr(t, z11);                                      // 22
    fe_mul(z5, t, z9);                                   // 2^5 - 1
    fe_sqr_n(t, z5, 5);   fe_mul(z10, t, z5);            // 2^10 - 1
    fe_sqr_n(t, z10, 10); fe_mul(z20, t, z10);           // 2^20 - 1
    fe_sqr_n(t, z20, 20); fe_mul(t, t, z20);             // 2^40 - 1
    fe_sqr_n(t, t, 10);   fe_mul(z50, t, z10);           // 2^50 - 1
    fe_sqr_n(t, z50, 50); fe_mul(z100, t, z50);          // 2^100 - 1
    fe_sqr_n(t, z100, 100); fe_mul(t, t, z100);          // 2^200 - 1
    fe_sqr_n(t, t, 50);   fe_mul(t, t, z50);             // 2^250 - 1
    fe_sqr_n(t, t, 5);    fe_mul(r, t, z11);             // 2^255 - 21 = p - 2
}

// The unique representative in [0, p). Inputs are < 2^256 = 2p + 38, so at most two subtractions.
// Fold bit 255 first (w < 2^255 + 19), then w >= p exactly when s = w + 19 >= 2^255,
// and then w - p = s - 2^255: one carry chain and a select, no compares.
__device__ __forceinline__ void fe_canon(fe& r, const fe& a) {
    uint32_t w[8], s[8];
    fe_split(w, a);
    const uint32_t k = (0u - (w[7] >> 31)) & 19u;
    w[7] &= 0x7FFFFFFFu;
    ED_ADD_SMALL(w, k);                                  // < 2^255 + 19
    asm("add.cc.u32 %0, %8, 19; addc.cc.u32 %1, %9, 0; addc.cc.u32 %2, %10, 0; addc.cc.u32 %3, %11, 0;"
        "addc.cc.u32 %4, %12, 0; addc.cc.u32 %5, %13, 0; addc.cc.u32 %6, %14, 0; addc.u32 %7, %15, 0;"
        : "=r"(s[0]), "=r"(s[1]), "=r"(s[2]), "=r"(s[3]), "=r"(s[4]), "=r"(s[5]), "=r"(s[6]), "=r"(s[7])
        : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7]));
    const uint32_t m = 0u - (s[7] >> 31);                // all ones when w >= p
    s[7] &= 0x7FFFFFFFu;
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = (s[i] & m) | (w[i] & ~m);
    fe_join(r, w);
}

__device__ __forceinline__ void ge_identity(ge& r) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) { r.X.v[i] = 0; r.Y.v[i] = 0; r.Z.v[i] = 0; r.T.v[i] = 0; }
    r.Y.v[0] = 1; r.Z.v[0] = 1;
}

__device__ __forceinline__ void ge_from_affine(ge& r, const fe& x, const fe& y) {
    r.X = x; r.Y = y;
    #pragma unroll
    for (int i = 0; i < 4; ++i) r.Z.v[i] = 0;
    r.Z.v[0] = 1;
    fe_mul(r.T, x, y);
}

// Unified addition (add-2008-hwcd-3, a = -1, k = 2d); complete on ed25519.
__device__ __forceinline__ void ge_add(ge& r, const ge& p, const ge& q) {
    fe A, B, C, D, E, F, G, H, t1, t2;
    fe_sub(t1, p.Y, p.X); fe_sub(t2, q.Y, q.X); fe_mul(A, t1, t2);
    fe_add(t1, p.Y, p.X); fe_add(t2, q.Y, q.X); fe_mul(B, t1, t2);
    fe_mul(C, p.T, q.T);  fe_mul(C, C, ED_2D);
    fe_mul(D, p.Z, q.Z);  fe_add(D, D, D);
    fe_sub(E, B, A); fe_sub(F, D, C); fe_add(G, D, C); fe_add(H, B, A);
    fe_mul(r.X, E, F); fe_mul(r.Y, G, H); fe_mul(r.T, E, H); fe_mul(r.Z, F, G);
}

// Doubling (dbl-2008-hwcd, a = -1).
__device__ __forceinline__ void ge_dbl(ge& r, const ge& p) {
    fe A, B, C, D, E, F, G, H, t;
    fe zero = {{ 0, 0, 0, 0 }};
    fe_sqr(A, p.X); fe_sqr(B, p.Y); fe_sqr(C, p.Z); fe_add(C, C, C);
    fe_sub(D, zero, A);                                  // a * A, a = -1
    fe_add(t, p.X, p.Y); fe_sqr(E, t); fe_sub(E, E, A); fe_sub(E, E, B);
    fe_add(G, D, B); fe_sub(F, G, C); fe_sub(H, D, B);
    fe_mul(r.X, E, F); fe_mul(r.Y, G, H); fe_mul(r.T, E, H); fe_mul(r.Z, F, G);
}

// r = k * p, k = 4 x 64-bit little-endian (any 256-bit value). Double-and-add:
// for setup and tests only, not for the hot loop.
static __device__ __noinline__ void ge_scalarmult(ge& r, const uint64_t k[4], const ge& p) {
    ge acc;
    ge_identity(acc);
    for (int bit = 255; bit >= 0; --bit) {
        ge_dbl(acc, acc);
        if ((k[bit >> 6] >> (bit & 63)) & 1) ge_add(acc, acc, p);
    }
    r = acc;
}

__device__ __forceinline__ void ge_base(ge& r) { ge_from_affine(r, ED_BX, ED_BY); }

// Affine canonical x, y of p.
__device__ __forceinline__ void ge_to_affine(fe& x, fe& y, const ge& p) {
    fe zi;
    fe_inv(zi, p.Z);
    fe_mul(x, p.X, zi); fe_canon(x, x);
    fe_mul(y, p.Y, zi); fe_canon(y, y);
}

// ---------------------------------------------------------------- fixed-base scalar mult
// Precomputed affine points in "niels" form: (y + x, y - x, 2d * x * y).
struct niels { fe ypx, ymx, xy2d; };

// Fixed-base windows of W bits: N windows of E points each, tab[E i + j] =
// (j + 1) * 2^(W i) * B, so a fixed-base multiplication is N mixed additions.
// Wider is faster as long as the table (N E 96 bytes) stays in L2: W = 16 is
// 16 additions with a 48 MB table, W = 12 is 22 with 4 MB (Solana picks W per
// GPU, kernels_sol.cu). ED_BASE_W = the default (the tests build with it).
template <int W> struct BaseWin {
    static_assert(W >= 2 && W <= 16, "fixed-base window: 2..16 bits");
    static constexpr int N = (256 + W - 1) / W, E = 1 << (W - 1), POINTS = N * E;
};
#ifndef ED_BASE_W
#define ED_BASE_W 16
#endif

// One table point per thread (launch POINTS threads): by W i doublings of B,
// a W-bit double-and-add and its own inversion, so even the 16-bit table
// builds in milliseconds.
template <int W = ED_BASE_W>
static __device__ __noinline__ void ge_build_base_point(niels* tab, int t) {
    const int i = t / BaseWin<W>::E, j = t % BaseWin<W>::E + 1;
    ge base, P;
    ge_base(base);
    for (int k = 0; k < W * i; ++k) ge_dbl(base, base);              // 2^(W i) * B
    ge_identity(P);
    for (int bit = W - 1; bit >= 0; --bit) {
        ge_dbl(P, P);
        if ((j >> bit) & 1) ge_add(P, P, base);
    }
    fe x, y, xy;
    ge_to_affine(x, y, P);
    niels& n = tab[t];
    fe_add(n.ypx, y, x); fe_canon(n.ypx, n.ypx);
    fe_sub(n.ymx, y, x); fe_canon(n.ymx, n.ymx);
    fe_mul(xy, x, y); fe_mul(xy, xy, ED_2D); fe_canon(n.xy2d, xy);
}

// r = p + q (q affine, niels form; madd-2008-hwcd-3 with Z2 = 1): 7 multiplications.
__device__ __forceinline__ void ge_madd(ge& r, const ge& p, const niels& q) {
    fe A, B, C, D, E, F, G, H, t;
    fe_sub(t, p.Y, p.X); fe_mul(A, t, q.ymx);
    fe_add(t, p.Y, p.X); fe_mul(B, t, q.ypx);
    fe_mul(C, p.T, q.xy2d);
    fe_add(D, p.Z, p.Z);
    fe_sub(E, B, A); fe_sub(F, D, C); fe_add(G, D, C); fe_add(H, B, A);
    fe_mul(r.X, E, F); fe_mul(r.Y, G, H); fe_mul(r.T, E, H); fe_mul(r.Z, F, G);
}

__device__ __forceinline__ void niels_load(niels& n, const niels* __restrict__ p) {
    const uint64_t* s = reinterpret_cast<const uint64_t*>(p);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { n.ypx.v[i] = __ldg(s + i); n.ymx.v[i] = __ldg(s + 4 + i); n.xy2d.v[i] = __ldg(s + 8 + i); }
}

// W bits of a 256-bit little-endian scalar at bit p (0 past the top).
__device__ __forceinline__ int sc_bits(const uint64_t a[4], int p, int w) {
    const int q = p >> 6, o = p & 63;
    uint64_t v = q < 4 ? a[q] >> o : 0;
    if (o + w > 64 && q + 1 < 4) v |= a[q + 1] << (64 - o);
    return (int)(v & ((1ull << w) - 1));
}

// r = a * B for a scalar a < 2^255 (any clamped ed25519 scalar), with the
// W-bit table: a = sum e_i 2^(W i), signed digits e_i in [-E, E] (E =
// 2^(W-1)), so N - 1 mixed additions and no doublings: the first nonzero
// digit's point is taken as is. -P in niels form: swap y+x / y-x, negate 2dxy.
template <int W = ED_BASE_W>
__device__ __forceinline__ void ge_scalarmult_base(ge& r, const uint64_t a[4], const niels* __restrict__ tab) {
    constexpr int N = BaseWin<W>::N, E = BaseWin<W>::E;
    int e[N];
    #pragma unroll
    for (int i = 0; i < N; ++i) e[i] = sc_bits(a, W * i, W);
    int carry = 0;
    #pragma unroll
    for (int i = 0; i < N - 1; ++i) {
        int v = e[i] + carry;
        carry = (v + E) >> W;
        e[i] = v - (carry << W);
    }
    e[N - 1] += carry;                                   // a < 2^255: the top digit stays <= E
    ge_identity(r);
    fe zero = {{ 0, 0, 0, 0 }};
    bool first = true;
    #pragma unroll 1
    for (int i = 0; i < N; ++i) {
        const int d = e[i];
        if (d == 0) continue;
        niels n;
        niels_load(n, tab + E * i + (d > 0 ? d : -d) - 1);
        if (d < 0) { const fe t = n.ypx; n.ypx = n.ymx; n.ymx = t; fe_sub(n.xy2d, zero, n.xy2d); }
        if (first) {                                     // r = this point: with a = 2x, b = 2y,
            fe a2, b2;                                   // (X:Y:Z:T) = (2a : 2b : 4 : ab)
            fe_sub(a2, n.ypx, n.ymx); fe_add(b2, n.ypx, n.ymx);
            fe_mul(r.T, a2, b2);
            fe_add(r.X, a2, a2); fe_add(r.Y, b2, b2);
            r.Z = {{ 4, 0, 0, 0 }};
            first = false;
        } else {
            ge_madd(r, r, n);
        }
    }
}

// ed25519 key derivation (RFC 8032 5.1.5): a = clamp(SHA-512(seed)[0..31])
// as a little-endian scalar, from the first 4 big-endian digest words.
__device__ __forceinline__ void ed_clamp(uint64_t a[4], const uint64_t h[4]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint64_t x = h[i];                         // big-endian word -> little-endian limb
        a[i] = ((x & 0xFFull) << 56) | ((x & 0xFF00ull) << 40) | ((x & 0xFF0000ull) << 24) | ((x & 0xFF000000ull) << 8) |
               ((x >> 8) & 0xFF000000ull) | ((x >> 24) & 0xFF0000ull) | ((x >> 40) & 0xFF00ull) | (x >> 56);
    }
    a[0] &= ~7ull;
    a[3] &= 0x7FFFFFFFFFFFFFFFull;
    a[3] |= 0x4000000000000000ull;
}

// RFC 8032 encoding: y little-endian, bit 255 = x & 1.
__device__ __forceinline__ void ge_compress(uint8_t out[32], const ge& p) {
    fe x, y;
    ge_to_affine(x, y, p);
    #pragma unroll
    for (int i = 0; i < 32; ++i) out[i] = (uint8_t)(y.v[i >> 3] >> (8 * (i & 7)));
    out[31] |= (uint8_t)((x.v[0] & 1) << 7);
}

} // namespace ed
