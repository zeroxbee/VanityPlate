// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate ed25519 kernels: Monero (XMR) primary-address prefixes.
// A separate compilation unit on purpose: its __constant__ data can't shift
// the constant layout of the secp256k1 kernels in kernels.cu (they stay
// machine-code identical).
//
// Address: Monero Base58 of 0x12 || S || V || checksum (95 chars). The first
// 11 chars are exactly the Base58 of the first 8-byte block, 0x12 || S[0..6],
// and S[0..6] are the low 56 bits of S's y (RFC 8032 encoding, little-endian;
// x's sign bit sits in byte 31). So a prefix search needs only y: no hash.
//
// Search, like the secp256k1 step kernel: each
// thread owns a center C and covers C + i*B, i = -H..H, per step with one
// batch inversion. Affine Edwards addition (a = -1), u = d*x1*x2*y1*y2:
//   C + iB:  x3 = (x1 y2 + y1 x2) / (1 + u),  y3 = (y1 y2 + x1 x2) / (1 - u)
//   C - iB:  (x2 -> -x2, so u -> -u)          y3 = (y1 y2 - x1 x2) / (1 + u)
// so the two values (1 - u), (1 + u) serve both points. Only y is needed for
// the score; the center move needs x and y.
// ============================================================================
#include "kernels_ed.h"
#include "types.h"
#include "ed25519.cuh"
#include <cstdio>

using namespace ed;

static constexpr int EH = VANITY_ED_GROUP_HALF;

// i*B for i = 1..H (affine x, y and d*x*y), and (2H+1)*B to move a center.
__constant__ fe c_edTx[EH], c_edTy[EH], c_edTdxy[EH];
__constant__ fe c_edSx, c_edSy, c_edSdxy;

// Scoring: pattern chars 0..10 (Bitcoin Base58 alphabet, either case), the
// prefix gate on the 8-byte block value, and the usual best-score state.
__constant__ uint8_t  c_xmData1[11], c_xmData2[11];
__constant__ uint8_t  c_xmScoreMax, c_xmScoreEnabled, c_xmPrefixLen;
__constant__ uint32_t c_xmGateCount;
__constant__ uint64_t c_xmGateLo[64], c_xmGateHi[64];
__constant__ char     c_xmB58[59] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

#ifdef VANITY_DEBUG_HITS
// Test instrumentation: every block value whose low 16 bits are 0 (1 in 65536).
struct EdDebugHit { uint32_t id; uint32_t pad; uint64_t offset; uint64_t block; };
__device__ EdDebugHit* d_edDbgHits;
__device__ unsigned long long d_edDbgCount, d_edDbgCap;
#endif

__device__ __forceinline__ uint64_t bswap64(uint64_t x) {
    const uint32_t lo = __byte_perm((uint32_t)x, 0, 0x0123), hi = __byte_perm((uint32_t)(x >> 32), 0, 0x0123);
    return ((uint64_t)lo << 32) | hi;
}

__device__ __forceinline__ void fe_one(fe& r) { r.v[0] = 1; r.v[1] = 0; r.v[2] = 0; r.v[3] = 0; }

// Score the address whose spend key has this y.
__device__ __forceinline__ void xmr_score(const fe& y, uint64_t offset, uint32_t id, Result* __restrict__ result,
                                          uint32_t& sink)
{
    fe yc;
    fe_canon(yc, y);
    const uint64_t block = (0x12ull << 56) | (bswap64(yc.v[0]) >> 8);   // 0x12, y bytes 0..6
    sink ^= (uint32_t)block;
#ifdef VANITY_DEBUG_HITS
    if ((block & 0xFFFF) == 0) {
        unsigned long long k = atomicAdd(&d_edDbgCount, 1ULL);
        if (k < d_edDbgCap) { d_edDbgHits[k].id = id; d_edDbgHits[k].offset = offset; d_edDbgHits[k].block = block; }
    }
#endif
    if (!c_xmScoreEnabled) return;
    const uint32_t n = c_xmGateCount;
    if (n) {
        bool in = false;
        for (uint32_t r = 0; r < n; ++r) in |= (block >= c_xmGateLo[r]) & (block <= c_xmGateHi[r]);
        if (!in) return;
    }
    // The 11 Base58 digits of the block, most significant first (rare path).
    uint8_t dg[11];
    uint64_t v = block;
    #pragma unroll 1
    for (int k = 10; k >= 0; --k) { dg[k] = (uint8_t)(v % 58); v /= 58; }
    int score = c_xmData1[0] ? 1 : 0;                    // '4' is fixed by the network byte
    #pragma unroll 1
    for (int pos = 1; pos < 11; ++pos) {
        if (!c_xmData1[pos]) continue;
        const char c = c_xmB58[dg[pos]];
        if (c == (char)c_xmData1[pos] || c == (char)c_xmData2[pos]) ++score;
        else break;
    }
    if (score > 0 && score > (int)c_xmScoreMax) {
        uint32_t prev = atomicAdd(&result[score].found, 1u);
        if (prev == 0) {
            result[score].foundId = id;
            result[score].variant = 0;
            result[score].offset  = offset;
            for (int i = 0; i < 8; ++i) result[score].foundHash[i] = (uint8_t)(block >> (56 - 8 * i));
            for (int i = 8; i < 20; ++i) result[score].foundHash[i] = 0;
        }
    }
}

// Table: i*B (i = 1..H) and (2H+1)*B, affine, into a device scratch buffer of
// (3H + 3) field elements; the host copies it into constant memory.
__global__ void ed_build_table(fe* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    ge B, P;
    ge_base(B);
    P = B;
    for (int i = 0; i < EH; ++i) {
        fe x, y, t;
        ge_to_affine(x, y, P);
        out[i] = x; out[EH + i] = y;
        fe_mul(t, x, y); fe_mul(t, t, ED_D); fe_canon(out[2 * EH + i], t);
        ge_add(P, P, B);
    }
    const uint64_t k[4] = { (uint64_t)(2 * EH + 1), 0, 0, 0 };
    ge S;
    ge_scalarmult(S, k, B);
    fe x, y, t;
    ge_to_affine(x, y, S);
    out[3 * EH] = x; out[3 * EH + 1] = y;
    fe_mul(t, x, y); fe_mul(t, t, ED_D); fe_canon(out[3 * EH + 2], t);
}

// Centers: thread id's first group covers keys k .. k + 2H with
// k = seed + id * 2^192 (top limb wraps mod 2^64, exactly as printed by the
// host), so its center is pub + (k + H) * B.
__global__ void ed_init(uint64_t* centers, uint32_t count,
                        uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
                        uint64_t px0, uint64_t px1, uint64_t px2, uint64_t px3,
                        uint64_t py0, uint64_t py1, uint64_t py2, uint64_t py3)
{
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    uint64_t k[4] = { s0, s1, s2, s3 + id };
    uint64_t c = 0;                                       // + H, with carry
    k[0] = adc(k[0], (uint64_t)EH, c);
    k[1] = adc(k[1], 0, c); k[2] = adc(k[2], 0, c); k[3] = adc(k[3], 0, c);
    ge B, P, Q;
    ge_base(B);
    ge_scalarmult(P, k, B);
    fe px = {{ px0, px1, px2, px3 }}, py = {{ py0, py1, py2, py3 }};
    ge_from_affine(Q, px, py);
    ge_add(P, P, Q);
    fe x, y;
    ge_to_affine(x, y, P);
    for (int l = 0; l < 4; ++l) { centers[(size_t)id * 8 + l] = x.v[l]; centers[(size_t)id * 8 + 4 + l] = y.v[l]; }
}

// At most 128 registers, so a 512-thread block fits (4 warps per scheduler
// instead of 3: +8% with H = 128). -DVANITY_XMR_NOCAP lifts the cap.
#ifndef VANITY_XMR_NOCAP
#define XMR_BOUNDS __launch_bounds__(512, 1)
#else
#define XMR_BOUNDS
#endif

// Key offset of C + iB in step s: (stepBase + s) * (2H+1) + H + i.
__global__ XMR_BOUNDS void xmr_step(uint64_t* __restrict__ centers, Result* __restrict__ result,
                         uint32_t count, uint32_t steps, uint64_t stepBase)
{
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    fe cx, cy;
    for (int l = 0; l < 4; ++l) { cx.v[l] = centers[(size_t)id * 8 + l]; cy.v[l] = centers[(size_t)id * 8 + 4 + l]; }
    fe one; fe_one(one);
    uint32_t sink = 0;
    fe prefix[2 * EH + 2];                               // running products of the 2H+2 denominators

    for (uint32_t s = 0; s < steps; ++s) {
        const uint64_t base = (stepBase + s) * (uint64_t)(2 * EH + 1) + EH;
        fe xyc, u, e;
        fe_mul(xyc, cx, cy);
        // Elements 0, 1: the center move, 1 + us and 1 - us.
        fe_mul(u, xyc, c_edSdxy);
        fe_add(prefix[0], one, u);
        fe_sub(e, one, u); fe_mul(prefix[1], prefix[0], e);
        // Elements 2i, 2i+1: 1 - u_i and 1 + u_i.
        for (int i = 1; i <= EH; ++i) {
            fe_mul(u, xyc, c_edTdxy[i - 1]);
            fe_sub(e, one, u); fe_mul(prefix[2 * i], prefix[2 * i - 1], e);
            fe_add(e, one, u); fe_mul(prefix[2 * i + 1], prefix[2 * i], e);
        }
        fe inv;
        fe_inv(inv, prefix[2 * EH + 1]);

        xmr_score(cy, base, id, result, sink);           // the center itself

        for (int i = EH; i >= 1; --i) {
            fe ea, eb, invA, invB, y1y2, x1x2, t, yp, ym;
            fe_mul(u, xyc, c_edTdxy[i - 1]);
            fe_sub(ea, one, u); fe_add(eb, one, u);
            fe_mul(invB, inv, prefix[2 * i]);     fe_mul(inv, inv, eb);   // 1/(1+u)
            fe_mul(invA, inv, prefix[2 * i - 1]); fe_mul(inv, inv, ea);   // 1/(1-u)
            fe_mul(y1y2, cy, c_edTy[i - 1]);
            fe_mul(x1x2, cx, c_edTx[i - 1]);
            fe_add(t, y1y2, x1x2); fe_mul(yp, t, invA);  // C + iB
            fe_sub(t, y1y2, x1x2); fe_mul(ym, t, invB);  // C - iB
            xmr_score(yp, base + i, id, result, sink);
            xmr_score(ym, base - i, id, result, sink);
        }

        // inv = 1 / ((1 + us)(1 - us)): move the center, C += (2H+1)*B.
        fe invMinus, invPlus, t1, t2, nx, ny;
        fe_mul(invMinus, inv, prefix[0]);                // 1/(1 - us): prefix[0] = 1 + us
        fe_mul(u, xyc, c_edSdxy);                        // us again (u held u_1)
        fe_sub(e, one, u);
        fe_mul(invPlus, inv, e);                         // 1/(1 + us)
        fe_mul(t1, cx, c_edSy); fe_mul(t2, cy, c_edSx); fe_add(t1, t1, t2); fe_mul(nx, t1, invPlus);
        fe_mul(t1, cy, c_edSy); fe_mul(t2, cx, c_edSx); fe_add(t1, t1, t2); fe_mul(ny, t1, invMinus);
        cx = nx; cy = ny;
    }
    // Benchmark-mode guard (as in the secp256k1 kernels): keep the work real.
    if (sink == 0xFFFFFFFFu && c_xmScoreMax == 0xFF) result[0].offset = sink;
    for (int l = 0; l < 4; ++l) { centers[(size_t)id * 8 + l] = cx.v[l]; centers[(size_t)id * 8 + 4 + l] = cy.v[l]; }
}

// ---------------------------------------------------------------- host API
void edBuildTables() {
    fe* d = nullptr;
    cudaMalloc(&d, (3 * EH + 3) * sizeof(fe));
    ed_build_table<<<1, 1>>>(d);
    cudaDeviceSynchronize();
    cudaMemcpyToSymbol(c_edTx,   d,              EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_edTy,   d + EH,         EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_edTdxy, d + 2 * EH,     EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_edSx,   d + 3 * EH,     sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_edSy,   d + 3 * EH + 1, sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_edSdxy, d + 3 * EH + 2, sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
    cudaFree(d);
}

// The tables (after edBuildTables) into a device buffer of 3H + 3 elements, in
// ed_build_table's layout: for kernels_xmr_end.cu (another compilation unit).
void edCopyTables(void* d_out) {
    fe* d = (fe*)d_out;
    cudaMemcpyFromSymbol(d,              c_edTx,   EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyFromSymbol(d + EH,         c_edTy,   EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyFromSymbol(d + 2 * EH,     c_edTdxy, EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyFromSymbol(d + 3 * EH,     c_edSx,   sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyFromSymbol(d + 3 * EH + 1, c_edSy,   sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyFromSymbol(d + 3 * EH + 2, c_edSdxy, sizeof(fe), 0, cudaMemcpyDeviceToDevice);
}

void edLaunchInit(uint64_t* d_centers, const uint64_t seed[4], const uint64_t pubX[4], const uint64_t pubY[4],
                  uint32_t count, uint32_t blockSize, cudaStream_t stream) {
    ed_init<<<(count + blockSize - 1) / blockSize, blockSize, 0, stream>>>(d_centers, count,
        seed[0], seed[1], seed[2], seed[3], pubX[0], pubX[1], pubX[2], pubX[3], pubY[0], pubY[1], pubY[2], pubY[3]);
}

void edLaunchStep(uint64_t* d_centers, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                  uint32_t blockSize, cudaStream_t stream) {
    xmr_step<<<(count + blockSize - 1) / blockSize, blockSize, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
}

int edStepBlocksPerSM(uint32_t blockSize) {
    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, xmr_step, (int)blockSize, 0);
    return blocks;
}

uint32_t edStepMaxBlockSize() {
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, xmr_step);
    return (uint32_t)attr.maxThreadsPerBlock & ~31u;
}

void xmrUploadScore(const uint8_t data1[11], const uint8_t data2[11], uint8_t scoreMax, bool enabled,
                    const uint64_t* gateLo, const uint64_t* gateHi, uint32_t gateCount, uint8_t prefixLen) {
    cudaMemcpyToSymbol(c_xmData1, data1, 11);
    cudaMemcpyToSymbol(c_xmData2, data2, 11);
    cudaMemcpyToSymbol(c_xmScoreMax, &scoreMax, 1);
    uint8_t en = enabled ? 1 : 0;
    cudaMemcpyToSymbol(c_xmScoreEnabled, &en, 1);
    if (gateCount > 64) gateCount = 64;
    if (gateCount) {
        cudaMemcpyToSymbol(c_xmGateLo, gateLo, gateCount * sizeof(uint64_t));
        cudaMemcpyToSymbol(c_xmGateHi, gateHi, gateCount * sizeof(uint64_t));
    }
    cudaMemcpyToSymbol(c_xmGateCount, &gateCount, sizeof(gateCount));
    cudaMemcpyToSymbol(c_xmPrefixLen, &prefixLen, 1);
}

void xmrUpdateScoreMax(uint8_t scoreMax) {
    cudaMemcpyToSymbol(c_xmScoreMax, &scoreMax, 1);
}

#ifdef VANITY_DEBUG_HITS
static EdDebugHit* g_edDbg = nullptr;
void edDebugHitsInit(unsigned long long cap) {
    cudaMalloc(&g_edDbg, cap * sizeof(EdDebugHit));
    unsigned long long zero = 0;
    cudaMemcpyToSymbol(d_edDbgHits, &g_edDbg, sizeof(g_edDbg));
    cudaMemcpyToSymbol(d_edDbgCount, &zero, sizeof(zero));
    cudaMemcpyToSymbol(d_edDbgCap, &cap, sizeof(cap));
}
void edDebugHitsDump(const char* path, const uint64_t seed[4], unsigned long long totalHashes) {
    cudaDeviceSynchronize();
    unsigned long long count = 0, cap = 0;
    cudaMemcpyFromSymbol(&count, d_edDbgCount, sizeof(count));
    cudaMemcpyFromSymbol(&cap, d_edDbgCap, sizeof(cap));
    unsigned long long n = count < cap ? count : cap;
    EdDebugHit* h = new EdDebugHit[n ? n : 1];
    cudaMemcpy(h, g_edDbg, n * sizeof(EdDebugHit), cudaMemcpyDeviceToHost);
    FILE* f = fopen(path, "w");
    fprintf(f, "seed %016llx%016llx%016llx%016llx\n", (unsigned long long)seed[3], (unsigned long long)seed[2],
            (unsigned long long)seed[1], (unsigned long long)seed[0]);
    fprintf(f, "group_half %d\ntotal %llu\ncount %llu\nstored %llu\n", EH, totalHashes, count, n);
    for (unsigned long long k = 0; k < n; ++k)
        fprintf(f, "%u %llu 0 %016llx\n", h[k].id, (unsigned long long)h[k].offset, (unsigned long long)h[k].block);
    fclose(f);
    delete[] h;
    fprintf(stderr, "debug: %llu hits (%llu stored) written to %s\n", count, n, path);
}
#endif
