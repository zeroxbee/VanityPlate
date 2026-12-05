// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: Tor v3 onion address prefixes (ed25519).
// A separate compilation unit, like kernels_ed.cu: its __constant__ data can't
// shift any other kernel's constant layout.
//
// Address: base32(PUBKEY | CHECKSUM | 0x03) + ".onion", PUBKEY = the RFC 8032
// encoding of the public key A (y little-endian, x's sign in bit 255). The
// base32 bit stream takes the bytes in order, most significant bit first, so
// chars 0..50 are y's bits alone: a prefix search needs only y, no hash.
//
// Keys: Tor stores the expanded secret (a clamped scalar a and a prefix), not a
// seed, so the search walks scalars directly: a = a0 + 8k (steps of 8 keep the
// low 3 clamping bits clear), A = a0*B + k*(8B). The GPU only ever gets a0*B.
// The walk is kernels_ed.cu's (one batch inversion per 2H+2 additions, affine
// Edwards a = -1), with 8B in place of B.
// ============================================================================
#include "kernels_onion.h"
#include "ed25519.cuh"

using namespace ed;

static constexpr int EH = VANITY_ED_GROUP_HALF;

// i*8B for i = 1..H (affine x, y and d*x*y), and (2H+1)*8B to move a center.
__constant__ fe c_onTx[EH], c_onTy[EH], c_onTdxy[EH];
__constant__ fe c_onSx, c_onSy, c_onSdxy;

// The pattern: base32 chars 0..11 as one 64-bit mask/value over the bit stream
// (byte 0 = the top byte), the fixed chars 12..33 one by one (rare path).
__constant__ uint64_t c_onGateMask, c_onGateValue;
__constant__ uint8_t  c_onFixed[ONION_MAX_CHARS], c_onValue[ONION_MAX_CHARS];
__constant__ uint8_t  c_onTail, c_onTarget, c_onEnabled;

__device__ __forceinline__ uint64_t on_bswap64(uint64_t x) {
    const uint32_t lo = __byte_perm((uint32_t)x, 0, 0x0123), hi = __byte_perm((uint32_t)(x >> 32), 0, 0x0123);
    return ((uint64_t)lo << 32) | hi;
}

__device__ __forceinline__ void on_fe_one(fe& r) { r.v[0] = 1; r.v[1] = 0; r.v[2] = 0; r.v[3] = 0; }

// The 5 bits of base32 char i, from the stream words w[0..2] (bits 0..191).
__device__ __forceinline__ uint32_t on_char(const uint64_t w[3], int i) {
    const int bit = 5 * i, word = bit >> 6, off = bit & 63;
    uint64_t v = w[word] << off;
    if (off > 59 && word < 2) v |= w[word + 1] >> (64 - off);
    return (uint32_t)(v >> 59);
}

// Score the address whose public key has this y: exact matches only.
__device__ __forceinline__ void onion_score(const fe& y, uint64_t offset, uint32_t id, Result* __restrict__ result,
                                            uint32_t& sink)
{
    fe yc;
    fe_canon(yc, y);
    uint64_t w[3];
    w[0] = on_bswap64(yc.v[0]);                          // y bytes 0..7: stream bits 0..63
    sink ^= (uint32_t)w[0];
    if (!c_onEnabled || (w[0] & c_onGateMask) != c_onGateValue) return;
    if (c_onTail) {                                      // fixed chars past the first 12 (rare)
        w[1] = on_bswap64(yc.v[1]);
        w[2] = on_bswap64(yc.v[2]);
        #pragma unroll 1
        for (int i = 12; i < ONION_MAX_CHARS; ++i)
            if (c_onFixed[i] && on_char(w, i) != c_onValue[i]) return;
    }
    const int slot = c_onTarget;
    uint32_t prev = atomicAdd(&result[slot].found, 1u);
    if (prev == 0) {
        result[slot].foundId = id;
        result[slot].variant = 0;
        result[slot].offset  = offset;
        for (int i = 0; i < 20; ++i) result[slot].foundHash[i] = (uint8_t)(yc.v[i >> 3] >> (8 * (i & 7)));
    }
}

// Tables: i*8B (i = 1..H) and (2H+1)*8B, affine, into a device scratch buffer
// of (3H + 3) field elements; the host copies it into constant memory.
__global__ void onion_build_table(fe* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    ge B, S8, P;
    ge_base(B);
    {                                                      // 8B, affine (Z = 1, T = xy) like ed_build_table's B
        const uint64_t eight[4] = { 8, 0, 0, 0 };
        ge_scalarmult(S8, eight, B);
        fe sx, sy;
        ge_to_affine(sx, sy, S8);
        ge_from_affine(S8, sx, sy);
    }
    P = S8;
    for (int i = 0; i < EH; ++i) {
        fe x, y, t;
        ge_to_affine(x, y, P);
        out[i] = x; out[EH + i] = y;
        fe_mul(t, x, y); fe_mul(t, t, ED_D); fe_canon(out[2 * EH + i], t);
        ge_add(P, P, S8);
    }
    const uint64_t k[4] = { (uint64_t)(2 * EH + 1) * 8, 0, 0, 0 };
    ge S;
    ge_scalarmult(S, k, B);
    fe x, y, t;
    ge_to_affine(x, y, S);
    out[3 * EH] = x; out[3 * EH + 1] = y;
    fe_mul(t, x, y); fe_mul(t, t, ED_D); fe_canon(out[3 * EH + 2], t);
}

// Centers: thread id's first group covers k .. k + 2H with k = seed + id * 2^192,
// so its center is pub + 8 (k + H) B.
__global__ void onion_init(uint64_t* centers, uint32_t count,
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
    const uint64_t k8[4] = { k[0] << 3, (k[1] << 3) | (k[0] >> 61), (k[2] << 3) | (k[1] >> 61), (k[3] << 3) | (k[2] >> 61) };
    ge B, P, Q;
    ge_base(B);
    ge_scalarmult(P, k8, B);
    fe px = {{ px0, px1, px2, px3 }}, py = {{ py0, py1, py2, py3 }};
    ge_from_affine(Q, px, py);
    ge_add(P, P, Q);
    fe x, y;
    ge_to_affine(x, y, P);
    for (int l = 0; l < 4; ++l) { centers[(size_t)id * 8 + l] = x.v[l]; centers[(size_t)id * 8 + 4 + l] = y.v[l]; }
}

// At most 128 registers, so a 512-thread block fits (as xmr_step).
#define ONION_BOUNDS __launch_bounds__(512, 1)

// Key offset of C + i(8B) in step s: (stepBase + s) * (2H+1) + H + i.
__global__ ONION_BOUNDS void onion_step(uint64_t* __restrict__ centers, Result* __restrict__ result,
                                        uint32_t count, uint32_t steps, uint64_t stepBase)
{
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    fe cx, cy;
    for (int l = 0; l < 4; ++l) { cx.v[l] = centers[(size_t)id * 8 + l]; cy.v[l] = centers[(size_t)id * 8 + 4 + l]; }
    fe one; on_fe_one(one);
    uint32_t sink = 0;
    fe prefix[2 * EH + 2];                               // running products of the 2H+2 denominators

    for (uint32_t s = 0; s < steps; ++s) {
        const uint64_t base = (stepBase + s) * (uint64_t)(2 * EH + 1) + EH;
        fe xyc, u, e;
        fe_mul(xyc, cx, cy);
        // Elements 0, 1: the center move, 1 + us and 1 - us.
        fe_mul(u, xyc, c_onSdxy);
        fe_add(prefix[0], one, u);
        fe_sub(e, one, u); fe_mul(prefix[1], prefix[0], e);
        // Elements 2i, 2i+1: 1 - u_i and 1 + u_i.
        for (int i = 1; i <= EH; ++i) {
            fe_mul(u, xyc, c_onTdxy[i - 1]);
            fe_sub(e, one, u); fe_mul(prefix[2 * i], prefix[2 * i - 1], e);
            fe_add(e, one, u); fe_mul(prefix[2 * i + 1], prefix[2 * i], e);
        }
        fe inv;
        fe_inv(inv, prefix[2 * EH + 1]);

        onion_score(cy, base, id, result, sink);         // the center itself

        for (int i = EH; i >= 1; --i) {
            fe ea, eb, invA, invB, y1y2, x1x2, t, yp, ym;
            fe_mul(u, xyc, c_onTdxy[i - 1]);
            fe_sub(ea, one, u); fe_add(eb, one, u);
            fe_mul(invB, inv, prefix[2 * i]);     fe_mul(inv, inv, eb);   // 1/(1+u)
            fe_mul(invA, inv, prefix[2 * i - 1]); fe_mul(inv, inv, ea);   // 1/(1-u)
            fe_mul(y1y2, cy, c_onTy[i - 1]);
            fe_mul(x1x2, cx, c_onTx[i - 1]);
            fe_add(t, y1y2, x1x2); fe_mul(yp, t, invA);  // C + i(8B)
            fe_sub(t, y1y2, x1x2); fe_mul(ym, t, invB);  // C - i(8B)
            onion_score(yp, base + i, id, result, sink);
            onion_score(ym, base - i, id, result, sink);
        }

        // inv = 1 / ((1 + us)(1 - us)): move the center, C += (2H+1)*8B.
        fe invMinus, invPlus, t1, t2, nx, ny;
        fe_mul(invMinus, inv, prefix[0]);                // 1/(1 - us): prefix[0] = 1 + us
        fe_mul(u, xyc, c_onSdxy);                        // us again (u held u_1)
        fe_sub(e, one, u);
        fe_mul(invPlus, inv, e);                         // 1/(1 + us)
        fe_mul(t1, cx, c_onSy); fe_mul(t2, cy, c_onSx); fe_add(t1, t1, t2); fe_mul(nx, t1, invPlus);
        fe_mul(t1, cy, c_onSy); fe_mul(t2, cx, c_onSx); fe_add(t1, t1, t2); fe_mul(ny, t1, invMinus);
        cx = nx; cy = ny;
    }
    // Benchmark-mode guard: keep the work real when nothing is scored.
    if (sink == 0xFFFFFFFFu && c_onTarget == 0xFF) result[0].offset = sink;
    for (int l = 0; l < 4; ++l) { centers[(size_t)id * 8 + l] = cx.v[l]; centers[(size_t)id * 8 + 4 + l] = cy.v[l]; }
}

// ---------------------------------------------------------------- host API
void onionBuildTables() {
    fe* d = nullptr;
    cudaMalloc(&d, (3 * EH + 3) * sizeof(fe));
    onion_build_table<<<1, 1>>>(d);
    cudaDeviceSynchronize();
    cudaMemcpyToSymbol(c_onTx,   d,              EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_onTy,   d + EH,         EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_onTdxy, d + 2 * EH,     EH * sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_onSx,   d + 3 * EH,     sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_onSy,   d + 3 * EH + 1, sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(c_onSdxy, d + 3 * EH + 2, sizeof(fe), 0, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
    cudaFree(d);
}

void onionLaunchInit(uint64_t* d_centers, const uint64_t seed[4], const uint64_t pubX[4], const uint64_t pubY[4],
                     uint32_t count, uint32_t blockSize, cudaStream_t stream) {
    onion_init<<<(count + blockSize - 1) / blockSize, blockSize, 0, stream>>>(d_centers, count,
        seed[0], seed[1], seed[2], seed[3], pubX[0], pubX[1], pubX[2], pubX[3], pubY[0], pubY[1], pubY[2], pubY[3]);
}

void onionLaunchStep(uint64_t* d_centers, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                     uint32_t blockSize, cudaStream_t stream) {
    onion_step<<<(count + blockSize - 1) / blockSize, blockSize, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
}

int onionStepBlocksPerSM(uint32_t blockSize) {
    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, onion_step, (int)blockSize, 0);
    return blocks;
}

uint32_t onionStepMaxBlockSize() {
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, onion_step);
    return (uint32_t)attr.maxThreadsPerBlock & ~31u;
}

void onionUploadPattern(const uint8_t fixed[ONION_MAX_CHARS], const uint8_t value[ONION_MAX_CHARS],
                        uint8_t target, bool enabled) {
    uint64_t mask = 0, val = 0;
    uint8_t tail = 0;
    for (int i = 0; i < ONION_MAX_CHARS; ++i) {
        if (!fixed[i]) continue;
        if (i < 12) {
            const int shift = 59 - 5 * i;                // char i = stream bits 5i..5i+4, bit 0 = the top bit
            mask |= 31ull << shift;
            val  |= (uint64_t)(value[i] & 31) << shift;
        } else {
            tail = 1;
        }
    }
    const uint8_t en = enabled ? 1 : 0;
    cudaMemcpyToSymbol(c_onGateMask, &mask, sizeof mask);
    cudaMemcpyToSymbol(c_onGateValue, &val, sizeof val);
    cudaMemcpyToSymbol(c_onFixed, fixed, ONION_MAX_CHARS);
    cudaMemcpyToSymbol(c_onValue, value, ONION_MAX_CHARS);
    cudaMemcpyToSymbol(c_onTail, &tail, 1);
    cudaMemcpyToSymbol(c_onTarget, &target, 1);
    cudaMemcpyToSymbol(c_onEnabled, &en, 1);
}
