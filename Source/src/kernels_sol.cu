// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate ed25519 kernels: Solana (SOL) address prefixes, and the coins
// whose address is the raw public key in a 5-bit alphabet (Stellar, Algorand,
// MultiversX: seed_step<W, true>, see bits_score). Own compilation unit (its constants
// can't shift the other coins' kernels).
//
// A Solana address is the Base58 (Bitcoin alphabet) of the 32-byte ed25519
// public key, read as a big-endian number N: 44 digits if N >= 58^43, else 43
// (a leading zero byte would add a '1'; such keys are never scored). Wallets
// import the 32-byte seed, and the scalar is clamp(SHA-512(seed)[0..31]), so
// there is no incremental shortcut: every candidate = SHA-512 + a fixed-base
// scalar multiplication (16..26 table additions, by the window width W picked
// for this GPU's L2, see solWindowBits) + its share of one batched inversion
// (K candidates per thread) to get y.
//
// Seeds: seed = master (32 bytes, -z) with its last 8
// bytes (a big-endian uint64) plus idx, idx = id * 2^40 + n, n = this
// thread's candidate counter. The exe reports idx; the frontend rebuilds the
// seed and derives and checks the keypair itself.
// ============================================================================
#include "kernels_sol.h"
#include "types.h"
#include "ed25519.cuh"
#include "sha512.cuh"
#include <cstdlib>

using namespace ed;

static constexpr int SK = VANITY_SOL_BATCH;

__constant__ uint8_t  c_solData1[20], c_solData2[20];
__constant__ uint8_t  c_solScoreMax, c_solScoreEnabled;
__constant__ uint32_t c_solGateCount;
__constant__ uint64_t c_solGateLo[128], c_solGateHi[128];
__constant__ char     c_solB58[59] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
// Bit-aligned coins have no gate; they reuse the gate slots (new __constant__s
// would shift the layout and change Solana's machine code): the public key's
// first 128 bits (bytes 0..15, big-endian) vs target T under mask M, E = a 1 at
// the last key bit of each fixed pattern char, base = fixed chars that lie
// entirely in a version byte (always matched).
#define c_bitT    (c_solGateLo)        // [0..1]
#define c_bitM    (c_solGateHi)        // [0..1]
#define c_bitE    (c_solGateLo + 2)    // [0..1]
#define c_bitBase (c_solGateCount)

__device__ __forceinline__ uint64_t bswap64s(uint64_t x) {
    const uint32_t lo = __byte_perm((uint32_t)x, 0, 0x0123), hi = __byte_perm((uint32_t)(x >> 32), 0, 0x0123);
    return ((uint64_t)lo << 32) | hi;
}

// Score a public key with this (affine, any representation) y; the sign bit
// of x only changes the last byte, so it doesn't matter for a prefix.
__device__ __forceinline__ void sol_score(const fe& y, uint64_t idx, uint32_t id, Result* __restrict__ result,
                                          uint32_t& sink)
{
    fe yc;
    fe_canon(yc, y);
    const uint64_t top = bswap64s(yc.v[0]);              // public key bytes 0..7, big-endian
    sink ^= (uint32_t)top;
    if (!c_solScoreEnabled) return;
    if ((top >> 56) == 0) return;                        // leading zero byte: address starts with '1'
    const uint32_t ng = c_solGateCount;
    if (ng) {
        bool in = false;
        for (uint32_t r = 0; r < ng; ++r) in |= (top >= c_solGateLo[r]) & (top <= c_solGateHi[r]);
        if (!in) return;
    }
    // Rare path: the Base58 digits of N (8 big-endian 32-bit words).
    uint32_t w[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint64_t be = bswap64s(yc.v[i]);           // bytes 8i..8i+7 as a big-endian word
        w[2 * i] = (uint32_t)(be >> 32); w[2 * i + 1] = (uint32_t)be;
    }
    w[7] &= ~0x80u;                                      // drop the (unknown here) sign bit: last digits only
    uint8_t dg[44];
    int L = 0;
    #pragma unroll 1
    for (; L < 44; ++L) {
        bool zero = true;
        uint64_t rem = 0;
        #pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const uint64_t cur = (rem << 32) | w[i];
            w[i] = (uint32_t)(cur / 58); rem = cur % 58;
            zero &= (w[i] == 0);
        }
        dg[L] = (uint8_t)rem;                            // least significant first
        if (zero) { ++L; break; }
    }
    int score = 0;
    #pragma unroll 1
    for (int pos = 0; pos < 20 && pos < L; ++pos) {
        if (!c_solData1[pos]) continue;
        const char c = c_solB58[dg[L - 1 - pos]];
        if (c == (char)c_solData1[pos] || c == (char)c_solData2[pos]) ++score;
        else break;
    }
    if (score > 0 && score > (int)c_solScoreMax) {
        uint32_t prev = atomicAdd(&result[score].found, 1u);
        if (prev == 0) {
            result[score].foundId = id;
            result[score].variant = 0;
            result[score].offset  = idx;
            for (int i = 0; i < 20; ++i) result[score].foundHash[i] = (uint8_t)(yc.v[i >> 3] >> (8 * (i & 7)));
        }
    }
}

// Score = fixed pattern chars before the first mismatching bit: every char
// whose last bit lies before it matched (chars are 5 consecutive bits).
__device__ __forceinline__ void bits_score(const fe& y, uint64_t idx, uint32_t id, Result* __restrict__ result,
                                           uint32_t& sink)
{
    fe yc;
    fe_canon(yc, y);
    const uint64_t s0 = bswap64s(yc.v[0]), s1 = bswap64s(yc.v[1]);
    sink ^= (uint32_t)s0;
    if (!c_solScoreEnabled) return;
    const uint64_t d0 = (s0 ^ c_bitT[0]) & c_bitM[0], d1 = (s1 ^ c_bitT[1]) & c_bitM[1];
    uint64_t e0 = c_bitE[0], e1 = c_bitE[1];
    if (d0) {
        const int p = __clzll(d0);                       // first mismatch: stream bit p
        e0 &= p ? ~0ull << (64 - p) : 0ull; e1 = 0;
    } else if (d1) {
        const int p = __clzll(d1);
        e1 &= p ? ~0ull << (64 - p) : 0ull;
    }
    const int score = (int)c_bitBase + __popcll(e0) + __popcll(e1);
    if (score > 0 && score > (int)c_solScoreMax) {
        uint32_t prev = atomicAdd(&result[score].found, 1u);
        if (prev == 0) {
            result[score].foundId = id;
            result[score].variant = 0;
            result[score].offset  = idx;
            for (int i = 0; i < 20; ++i) result[score].foundHash[i] = (uint8_t)(yc.v[i >> 3] >> (8 * (i & 7)));
        }
    }
}

template <int W>
__global__ void sol_build_table(niels* tab) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < BaseWin<W>::POINTS) ge_build_base_point<W>(tab, t);
}

// The step kernel for all seed coins: BITS = bits_score (Stellar, Algorand,
// MultiversX), else sol_score (Solana).
template <int W, bool BITS>
__global__ void seed_step(Result* __restrict__ result, uint32_t count, uint32_t steps, uint64_t stepBase,
                          uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3, const niels* __restrict__ tab)
{
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    uint32_t sink = 0;
    fe Y[SK], Z[SK], pre[SK];
    for (uint32_t s = 0; s < steps; ++s) {
        const uint64_t n0 = (stepBase + s) * (uint64_t)SK;
        #pragma unroll 1
        for (int c = 0; c < SK; ++c) {
            const uint64_t idx = ((uint64_t)id << 40) | (n0 + c);
            const uint64_t msg[4] = { m0, m1, m2, m3 + idx };
            uint64_t h[4], a[4];
#ifdef VANITY_SOL_NO_SHA   // measurement only: skips SHA-512, keys are WRONG
            h[0] = msg[0]; h[1] = msg[1]; h[2] = msg[2]; h[3] = msg[3];
#else
            sha512_32_first(msg, h);
#endif
            ed_clamp(a, h);
            ge P;
            ge_scalarmult_base<W>(P, a, tab);
            Y[c] = P.Y; Z[c] = P.Z;
            if (c == 0) pre[0] = P.Z; else fe_mul(pre[c], pre[c - 1], P.Z);
        }
        fe inv;
        fe_inv(inv, pre[SK - 1]);
        #pragma unroll 1
        for (int c = SK - 1; c >= 0; --c) {
            fe zi;
            if (c > 0) { fe_mul(zi, inv, pre[c - 1]); fe_mul(inv, inv, Z[c]); }
            else zi = inv;
            fe y;
            fe_mul(y, Y[c], zi);
            if (BITS) bits_score(y, ((uint64_t)id << 40) | (n0 + c), id, result, sink);
            else      sol_score(y, ((uint64_t)id << 40) | (n0 + c), id, result, sink);
        }
    }
    if (sink == 0xFFFFFFFFu && c_solScoreMax == 0xFF) result[0].offset = sink;   // keep -0 honest
}

// ---------------------------------------------------------------- host API
// One process per GPU (main.cpp binds the device), so plain globals are fine.
static niels* g_solTab = nullptr;
static int g_solW = 0;

template <int W> static size_t tableBytes() { return (size_t)BaseWin<W>::POINTS * sizeof(niels); }

// The widest window whose table fits in ~80% of this GPU's L2 (the lookups are
// random, so a table spilling to DRAM would cost more than the additions it
// saves). VANITY_SOL_WINDOW=10/12/14/16 overrides (for measuring).
int solWindowBits() {
    if (g_solW) return g_solW;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    const size_t l2 = (size_t)prop.l2CacheSize * 4 / 5;
    g_solW = tableBytes<16>() <= l2 ? 16 : tableBytes<14>() <= l2 ? 14 : tableBytes<12>() <= l2 ? 12 : 10;
    if (const char* s = std::getenv("VANITY_SOL_WINDOW")) {
        const int w = std::atoi(s);
        if (w == 10 || w == 12 || w == 14 || w == 16) g_solW = w;
    }
    return g_solW;
}

size_t solTableBytes() {
    switch (solWindowBits()) {
        case 16: return tableBytes<16>();
        case 14: return tableBytes<14>();
        case 12: return tableBytes<12>();
        default: return tableBytes<10>();
    }
}

template <int W> static void buildTable() {
    if (!g_solTab) cudaMalloc(&g_solTab, tableBytes<W>());
    sol_build_table<W><<<(BaseWin<W>::POINTS + 127) / 128, 128>>>(g_solTab);
    cudaDeviceSynchronize();
}

// The table on the device (for kernels_seed_end.cu), after solBuildTables.
const void* solTableDevice() { return g_solTab; }

void solBuildTables() {
    switch (solWindowBits()) {
        case 16: buildTable<16>(); break;
        case 14: buildTable<14>(); break;
        case 12: buildTable<12>(); break;
        default: buildTable<10>(); break;
    }
}

template <int W> static void launchStep(bool bits, Result* d_result, uint32_t count, uint32_t steps,
                                        uint64_t stepBase, const uint64_t master[4], uint32_t blockSize,
                                        cudaStream_t stream) {
    const uint32_t grid = (count + blockSize - 1) / blockSize;
    if (bits)
        seed_step<W, true><<<grid, blockSize, 0, stream>>>(d_result, count, steps, stepBase,
            master[0], master[1], master[2], master[3], g_solTab);
    else
        seed_step<W, false><<<grid, blockSize, 0, stream>>>(d_result, count, steps, stepBase,
            master[0], master[1], master[2], master[3], g_solTab);
}

void solLaunchStep(bool bits, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                   const uint64_t master[4], uint32_t blockSize, cudaStream_t stream) {
    switch (solWindowBits()) {
        case 16: launchStep<16>(bits, d_result, count, steps, stepBase, master, blockSize, stream); break;
        case 14: launchStep<14>(bits, d_result, count, steps, stepBase, master, blockSize, stream); break;
        case 12: launchStep<12>(bits, d_result, count, steps, stepBase, master, blockSize, stream); break;
        default: launchStep<10>(bits, d_result, count, steps, stepBase, master, blockSize, stream); break;
    }
}

static const void* stepKernel(bool bits) {
    switch (solWindowBits()) {
        case 16: return bits ? (const void*)seed_step<16, true> : (const void*)seed_step<16, false>;
        case 14: return bits ? (const void*)seed_step<14, true> : (const void*)seed_step<14, false>;
        case 12: return bits ? (const void*)seed_step<12, true> : (const void*)seed_step<12, false>;
        default: return bits ? (const void*)seed_step<10, true> : (const void*)seed_step<10, false>;
    }
}

int solStepBlocksPerSM(bool bits, uint32_t blockSize) {
    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, stepKernel(bits), (int)blockSize, 0);
    return blocks;
}

uint32_t solStepMaxBlockSize(bool bits) {
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, stepKernel(bits));
    return (uint32_t)attr.maxThreadsPerBlock & ~31u;
}

void solUploadScore(const uint8_t data1[20], const uint8_t data2[20], uint8_t scoreMax, bool enabled,
                    const uint64_t* gateLo, const uint64_t* gateHi, uint32_t gateCount) {
    cudaMemcpyToSymbol(c_solData1, data1, 20);
    cudaMemcpyToSymbol(c_solData2, data2, 20);
    cudaMemcpyToSymbol(c_solScoreMax, &scoreMax, 1);
    uint8_t en = enabled ? 1 : 0;
    cudaMemcpyToSymbol(c_solScoreEnabled, &en, 1);
    if (gateCount > 128) gateCount = 128;
    if (gateCount) {
        cudaMemcpyToSymbol(c_solGateLo, gateLo, gateCount * sizeof(uint64_t));
        cudaMemcpyToSymbol(c_solGateHi, gateHi, gateCount * sizeof(uint64_t));
    }
    cudaMemcpyToSymbol(c_solGateCount, &gateCount, sizeof(gateCount));
}

void bitsUploadScore(const uint64_t target[2], const uint64_t mask[2], const uint64_t ends[2], uint32_t base,
                     uint8_t scoreMax, bool enabled) {
    const uint64_t lo[4] = { target[0], target[1], ends[0], ends[1] };
    cudaMemcpyToSymbol(c_solGateLo, lo, sizeof(lo));
    cudaMemcpyToSymbol(c_solGateHi, mask, 2 * sizeof(uint64_t));
    cudaMemcpyToSymbol(c_solGateCount, &base, sizeof(base));
    cudaMemcpyToSymbol(c_solScoreMax, &scoreMax, 1);
    uint8_t en = enabled ? 1 : 0;
    cudaMemcpyToSymbol(c_solScoreEnabled, &en, 1);
}

void solUpdateScoreMax(uint8_t scoreMax) {
    cudaMemcpyToSymbol(c_solScoreMax, &scoreMax, 1);
}
