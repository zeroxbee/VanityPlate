// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: Monero end patterns, the view-key search (stage 2).
// The spend key S is fixed (stage 1, or the user's), and V = v B is searched
// the same way xmr_step searches S: each thread owns a center C and covers
// C + iB, i = -H..H, per step with one batch inversion (kernels_ed.cu has the
// formulas). A separate compilation unit, so xmr_step's constant layout and
// machine code stay as they are.
//
// The address end (Monero Base58 works in independent 8-byte blocks):
//   chars 77-87 (11) = block 7 = V[23..30]: exact from V's y (bytes 23-30 of
//                      the encoding carry no sign bit)
//   chars 88-94 (7)  = block 8 = V[31] || checksum, N = V[31] * 2^32 + c,
//                      c = the first 4 bytes of keccak256(0x12 || S || V)
// Per point: block 7's fixed chars first (exact), then char 88 (the 7th from
// the end): floor(N / 58^6) is floor(V[31] * 2^32 / 58^6) + 0 or 1, since
// c < 2^32 < 58^6, tried for both values of V[31]'s top bit (x's sign, not
// known yet). The few points left get x (one more multiplication with the
// inverse at hand), the real V[31], char 88 again, and go to a per-warp queue:
// when 32 have gathered, the warp runs 32 keccaks at once and scores the last
// 7 chars (as the Base58Check queue in coin_btc.cuh). Exact matches only.
// ============================================================================
#include "kernels_xmr_end.h"
#include "kernels_ed.h"
#include "types.h"
#include "ed25519.cuh"
#include "keccak.cuh"

using namespace ed;

static constexpr int EH = VANITY_ED_GROUP_HALF;

// i*B for i = 1..H and (2H+1)*B (copied from kernels_ed.cu's tables).
__constant__ fe c_eeTx[EH], c_eeTy[EH], c_eeTdxy[EH];
__constant__ fe c_eeSx, c_eeSy, c_eeSdxy;

// Pattern: address chars 77..94 as Base58 digits (j = position - 77; 0xFF =
// any), w2 = the other case's digit (0xFF = none). b7Iters = how many of
// block 7's digits to produce, from its last one (pos 87) back to its
// first fixed char; 0 = none fixed.
__constant__ uint8_t  c_xeW1[18], c_xeW2[18];
__constant__ uint8_t  c_xeB7Iters, c_xeTarget, c_xeEnabled;
// keccak lanes 0..3 = 0x12 || S[0..30] (little-endian), lane 4's low byte = S[31].
__constant__ uint64_t c_xeLane[5];

__device__ __forceinline__ uint64_t xe_bswap64(uint64_t x) {
    const uint32_t lo = __byte_perm((uint32_t)x, 0, 0x0123), hi = __byte_perm((uint32_t)(x >> 32), 0, 0x0123);
    return ((uint64_t)lo << 32) | hi;
}

__device__ __forceinline__ void xe_one(fe& r) { r.v[0] = 1; r.v[1] = 0; r.v[2] = 0; r.v[3] = 0; }

__device__ __forceinline__ bool xe_is(uint32_t digit, int j) {
    return digit == c_xeW1[j] || digit == c_xeW2[j];
}

// Char 88's digit before the checksum: floor(V[31] * 2^32 / 58^6).
__device__ __forceinline__ uint32_t xe_top(uint32_t v31) {
    return (uint32_t)(((uint64_t)v31 << 32) / 38068692544ull);
}

// Char 88 can be d or d + 1 (the checksum's carry).
__device__ __forceinline__ bool xe_88_possible(uint32_t v31) {
    if (c_xeW1[11] == 0xFF) return true;
    const uint32_t d = xe_top(v31);
    return xe_is(d, 11) || xe_is(d + 1, 11);
}

// Block 7's fixed chars (exact) and char 88 for either sign. yc = canonical y.
__device__ __forceinline__ bool xe_pre(const fe& yc) {
    const int iters = c_xeB7Iters;
    if (iters) {
        uint64_t b = xe_bswap64((yc.v[2] >> 56) | (yc.v[3] << 8));   // V[23..30], big-endian
        #pragma unroll 1
        for (int k = 0; k < iters; ++k) {                // digit 10 - k = char 87 - k
            const int j = 10 - k;
            const uint32_t dg = (uint32_t)(b % 58);
            b /= 58;
            if (c_xeW1[j] != 0xFF && !xe_is(dg, j)) return false;
        }
    }
    const uint32_t y31 = (uint32_t)(yc.v[3] >> 56);      // < 0x80: y < 2^255
    return xe_88_possible(y31) || xe_88_possible(y31 | 0x80);
}

// ---------------------------------------------------------------- the queue
// [word][warp][slot]: V (8 words, little-endian), offset lo / hi, lane.
#define XE_WARPS 16
__shared__ uint32_t s_xq[11][XE_WARPS][32];
__shared__ uint32_t s_xn[XE_WARPS];

// keccak256(0x12 || S || V)[:4], then the last 7 chars; record exact matches.
__device__ __forceinline__ void xe_score_queued(const uint64_t V[4], uint64_t offset, uint32_t id,
                                                Result* __restrict__ result) {
    uint64_t s[25];
    #pragma unroll
    for (int i = 0; i < 25; ++i) s[i] = 0;
    s[0] = c_xeLane[0]; s[1] = c_xeLane[1]; s[2] = c_xeLane[2]; s[3] = c_xeLane[3];
    s[4] = c_xeLane[4] | (V[0] << 8);
    s[5] = (V[0] >> 56) | (V[1] << 8);
    s[6] = (V[1] >> 56) | (V[2] << 8);
    s[7] = (V[2] >> 56) | (V[3] << 8);
    s[8] = (V[3] >> 56) | (0x01ull << 8);                // 65 bytes, then Keccak's 0x01 padding
    s[16] = 0x80ull << 56;                               // ... and 0x80 at byte 135 (rate 136)
    secp256k1_gpu::keccak_f1600(s);
    const uint64_t c = ((s[0] & 0xFF) << 24) | (((s[0] >> 8) & 0xFF) << 16) | (((s[0] >> 16) & 0xFF) << 8) | ((s[0] >> 24) & 0xFF);
    const uint64_t v31 = V[3] >> 56;
    uint64_t n = (v31 << 32) | c;
    const uint64_t last = n;
    #pragma unroll 1
    for (int j = 17; j >= 11; --j) {                     // chars 94 .. 88
        const uint32_t dg = (uint32_t)(n % 58);
        n /= 58;
        if (c_xeW1[j] != 0xFF && !xe_is(dg, j)) return;
    }
    const int score = c_xeTarget;
    uint32_t prev = atomicAdd(&result[score].found, 1u);
    if (prev == 0) {
        result[score].foundId = id;
        result[score].variant = 0;
        result[score].offset  = offset;
        const uint64_t b7 = xe_bswap64((V[2] >> 56) | (V[3] << 8));
        for (int i = 0; i < 8; ++i) result[score].foundHash[i] = (uint8_t)(b7 >> (56 - 8 * i));
        for (int i = 0; i < 5; ++i) result[score].foundHash[8 + i] = (uint8_t)(last >> (32 - 8 * i));
        for (int i = 13; i < 20; ++i) result[score].foundHash[i] = 0;
    }
}

__device__ __forceinline__ void xe_run(uint32_t n, uint32_t id, Result* __restrict__ result) {
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __syncwarp();
    if (lane < n) {
        uint64_t V[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) V[k] = (uint64_t)s_xq[2 * k][w][lane] | ((uint64_t)s_xq[2 * k + 1][w][lane] << 32);
        const uint64_t offset = (uint64_t)s_xq[8][w][lane] | ((uint64_t)s_xq[9][w][lane] << 32);
        xe_score_queued(V, offset, id - lane + s_xq[10][w][lane], result);
    }
    __syncwarp();
}

// Every lane calls this (the step loops are uniform); cand = this lane's point.
__device__ __forceinline__ void xe_push(bool cand, const uint64_t V[4], uint64_t offset, uint32_t id,
                                        Result* __restrict__ result) {
    const uint32_t m = __ballot_sync(0xffffffffu, cand);
    if (m == 0) return;
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    uint32_t n = s_xn[w];
    if (n + __popc(m) > 32) { xe_run(n, id, result); n = 0; }
    if (cand) {
        const uint32_t slot = n + __popc(m & ((1u << lane) - 1));
        #pragma unroll
        for (int k = 0; k < 4; ++k) { s_xq[2 * k][w][slot] = (uint32_t)V[k]; s_xq[2 * k + 1][w][slot] = (uint32_t)(V[k] >> 32); }
        s_xq[8][w][slot] = (uint32_t)offset;
        s_xq[9][w][slot] = (uint32_t)(offset >> 32);
        s_xq[10][w][slot] = lane;
    }
    n += __popc(m);
    if (n == 32) { xe_run(32, id, result); n = 0; }
    __syncwarp();
    if (lane == 0) s_xn[w] = n;
    __syncwarp();
}

// One point: y -> filters -> x (only for the points they keep) -> queue.
// C + iB: x = (x1 y2 + y1 x2) / (1 + u); C - iB: x = (x1 y2 - y1 x2) / (1 - u),
// with inv = that inverse (at hand from the batch). tx = nullptr: the center
// itself, x = cx.
__device__ __forceinline__ void xe_point(const fe& y, const fe& cx, const fe& cy, const fe* tx, const fe* ty,
                                         const fe& inv, bool minus, uint64_t offset, uint32_t id,
                                         Result* __restrict__ result) {
    bool cand = false;
    uint64_t V[4] = { 0, 0, 0, 0 };
    if (c_xeEnabled) {
        fe yc;
        fe_canon(yc, y);
        if (xe_pre(yc)) {
            fe x, xc;
            if (tx == nullptr) {
                x = cx;
            } else {
                fe a, b;
                fe_mul(a, cx, *ty);
                fe_mul(b, cy, *tx);
                if (minus) fe_sub(a, a, b); else fe_add(a, a, b);
                fe_mul(x, a, inv);
            }
            fe_canon(xc, x);
            V[0] = yc.v[0]; V[1] = yc.v[1]; V[2] = yc.v[2];
            V[3] = yc.v[3] | (xc.v[0] << 63);                // RFC 8032: x's sign in the top bit
            cand = xe_88_possible((uint32_t)(V[3] >> 56));
        }
    }
    xe_push(cand, V, offset, id, result);
}

#ifndef VANITY_XMR_NOCAP
#define XE_BOUNDS __launch_bounds__(512, 1)
#else
#define XE_BOUNDS
#endif

// Key offset of C + iB in step s: (stepBase + s) * (2H+1) + H + i (as xmr_step).
__global__ XE_BOUNDS void xmr_end_step(uint64_t* __restrict__ centers, Result* __restrict__ result,
                                       uint32_t count, uint32_t steps, uint64_t stepBase)
{
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    if ((threadIdx.x & 31) == 0) s_xn[threadIdx.x >> 5] = 0;
    __syncwarp();
    fe cx, cy;
    for (int l = 0; l < 4; ++l) { cx.v[l] = centers[(size_t)id * 8 + l]; cy.v[l] = centers[(size_t)id * 8 + 4 + l]; }
    fe one; xe_one(one);
    fe prefix[2 * EH + 2];

    for (uint32_t s = 0; s < steps; ++s) {
        const uint64_t base = (stepBase + s) * (uint64_t)(2 * EH + 1) + EH;
        fe xyc, u, e;
        fe_mul(xyc, cx, cy);
        fe_mul(u, xyc, c_eeSdxy);
        fe_add(prefix[0], one, u);
        fe_sub(e, one, u); fe_mul(prefix[1], prefix[0], e);
        for (int i = 1; i <= EH; ++i) {
            fe_mul(u, xyc, c_eeTdxy[i - 1]);
            fe_sub(e, one, u); fe_mul(prefix[2 * i], prefix[2 * i - 1], e);
            fe_add(e, one, u); fe_mul(prefix[2 * i + 1], prefix[2 * i], e);
        }
        fe inv;
        fe_inv(inv, prefix[2 * EH + 1]);

        xe_point(cy, cx, cy, nullptr, nullptr, one, false, base, id, result);   // the center itself

        for (int i = EH; i >= 1; --i) {
            fe ea, eb, invA, invB, y1y2, x1x2, t, yp, ym;
            fe_mul(u, xyc, c_eeTdxy[i - 1]);
            fe_sub(ea, one, u); fe_add(eb, one, u);
            fe_mul(invB, inv, prefix[2 * i]);     fe_mul(inv, inv, eb);   // 1/(1+u)
            fe_mul(invA, inv, prefix[2 * i - 1]); fe_mul(inv, inv, ea);   // 1/(1-u)
            fe_mul(y1y2, cy, c_eeTy[i - 1]);
            fe_mul(x1x2, cx, c_eeTx[i - 1]);
            fe_add(t, y1y2, x1x2); fe_mul(yp, t, invA);  // C + iB: y = (y1y2 + x1x2) / (1 - u)
            fe_sub(t, y1y2, x1x2); fe_mul(ym, t, invB);  // C - iB: y = (y1y2 - x1x2) / (1 + u)
            xe_point(yp, cx, cy, &c_eeTx[i - 1], &c_eeTy[i - 1], invB, false, base + i, id, result);
            xe_point(ym, cx, cy, &c_eeTx[i - 1], &c_eeTy[i - 1], invA, true,  base - i, id, result);
        }

        // inv = 1 / ((1 + us)(1 - us)): move the center, C += (2H+1)*B.
        fe invMinus, invPlus, t1, t2, nx, ny;
        fe_mul(invMinus, inv, prefix[0]);
        fe_mul(u, xyc, c_eeSdxy);
        fe_sub(e, one, u);
        fe_mul(invPlus, inv, e);
        fe_mul(t1, cx, c_eeSy); fe_mul(t2, cy, c_eeSx); fe_add(t1, t1, t2); fe_mul(nx, t1, invPlus);
        fe_mul(t1, cy, c_eeSy); fe_mul(t2, cx, c_eeSx); fe_add(t1, t1, t2); fe_mul(ny, t1, invMinus);
        cx = nx; cy = ny;
    }
    const uint32_t n = s_xn[threadIdx.x >> 5];           // what's left in the queue
    if (n) xe_run(n, id, result);
    for (int l = 0; l < 4; ++l) { centers[(size_t)id * 8 + l] = cx.v[l]; centers[(size_t)id * 8 + 4 + l] = cy.v[l]; }
}

// ---------------------------------------------------------------- host API
void xmrEndBuildTables() {
    fe* d = nullptr;
    cudaMalloc(&d, (3 * EH + 3) * sizeof(fe));
    edCopyTables(d);                                      // kernels_ed.cu's i*B tables, already built
    cudaMemcpyToSymbol(c_eeTx,   d,              EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_eeTy,   d + EH,         EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_eeTdxy, d + 2 * EH,     EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_eeSx,   d + 3 * EH,     sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_eeSy,   d + 3 * EH + 1, sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_eeSdxy, d + 3 * EH + 2, sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
    cudaFree(d);
}

void xmrEndUploadSpend(const uint8_t S[32]) {
    uint8_t b[40] = {};
    b[0] = 0x12;
    for (int i = 0; i < 32; ++i) b[1 + i] = S[i];
    uint64_t lane[5];
    for (int l = 0; l < 4; ++l) {
        lane[l] = 0;
        for (int k = 7; k >= 0; --k) lane[l] = (lane[l] << 8) | b[8 * l + k];
    }
    lane[4] = b[32];                                      // S[31]; V follows in the kernel
    cudaMemcpyToSymbol(c_xeLane, lane, sizeof(lane));
}

void xmrEndUploadPattern(const uint8_t w1[18], const uint8_t w2[18], uint8_t target, bool enabled) {
    uint8_t iters = 0;
    for (int j = 0; j < 11; ++j)
        if (w1[j] != 0xFF) { iters = (uint8_t)(11 - j); break; }
    uint8_t en = enabled ? 1 : 0;
    cudaMemcpyToSymbol(c_xeW1, w1, 18);
    cudaMemcpyToSymbol(c_xeW2, w2, 18);
    cudaMemcpyToSymbol(c_xeB7Iters, &iters, 1);
    cudaMemcpyToSymbol(c_xeTarget, &target, 1);
    cudaMemcpyToSymbol(c_xeEnabled, &en, 1);
}

void xmrEndLaunchStep(uint64_t* d_centers, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                      uint32_t blockSize, cudaStream_t stream) {
    xmr_end_step<<<(count + blockSize - 1) / blockSize, blockSize, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
}

int xmrEndBlocksPerSM(uint32_t blockSize) {
    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, xmr_end_step, (int)blockSize, 0);
    return blocks;
}

uint32_t xmrEndMaxBlockSize() {
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, xmr_end_step);
    uint32_t m = (uint32_t)attr.maxThreadsPerBlock & ~31u;
    return m > 32 * XE_WARPS ? 32 * XE_WARPS : m;        // the queue holds 16 warps per block
}
