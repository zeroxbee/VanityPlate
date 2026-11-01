// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate ed25519 kernels: END patterns for the seed coins (Solana,
// Stellar, Algorand, MultiversX), i.e. patterns that fix characters past the
// prefix window. Own compilation unit: prefix-only searches keep running
// kernels_sol.cu unchanged (same machine code); only these kernels pay for
// what the address end needs:
//   - x's sign bit, the public key's last bit (x = X / Z: one more
//     multiplication per key, from the same batched inversion);
//   - the address checksum when the pattern fixes its characters (Stellar
//     CRC16, Algorand SHA-512/256, MultiversX bech32), computed only when
//     everything before it matched.
// The candidate loop is the one of kernels_sol.cu (seed_step), plus X.
// ============================================================================
#include "kernels_seed_end.h"
#include "kernels_sol.h"
#include "types.h"
#include "ed25519.cuh"
#include "sha512.cuh"

using namespace ed;

static constexpr int SK = VANITY_SOL_BATCH;

__constant__ uint8_t  c_eScoreMax, c_eScoreEnabled;
// Solana: prefix chars 0..19 and their gate (as kernels_sol.cu), the suffix =
// the last c_eSfxLen chars left to right (data1 = char or 0, data2 = other case).
__constant__ uint8_t  c_eData1[20], c_eData2[20], c_eSfx1[10], c_eSfx2[10];
__constant__ uint32_t c_eSfxLen, c_ePrefixFixed, c_eGateCount;
__constant__ uint64_t c_eGateLo[128], c_eGateHi[128];
__constant__ char     c_eB58[59] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
// Bit coins: the address as one bit stream in key coordinates. Words 0..3 =
// key bits 0..255 (big-endian), word 4 = what follows the key: Stellar CRC16
// (low byte first), Algorand 4 checksum bytes + 2 pad bits, MultiversX 4 pad
// bits + the 30-bit bech32 checksum. T = target, M = mask, E = a 1 at the last
// bit of each fixed char; base = fixed chars inside Stellar's version byte.
// kind: 0 XLM, 1 ALGO, 2 EGLD; tail0 = the CRC / polymod state after what
// precedes the key (Stellar's version byte, MultiversX's "erd" hrp).
__constant__ uint64_t c_eT[5], c_eM[5], c_eE[5];
__constant__ uint32_t c_eBase, c_eKind, c_eTail0;

__device__ __forceinline__ uint64_t bswap64e(uint64_t x) {
    const uint32_t lo = __byte_perm((uint32_t)x, 0, 0x0123), hi = __byte_perm((uint32_t)(x >> 32), 0, 0x0123);
    return ((uint64_t)lo << 32) | hi;
}

__device__ __forceinline__ void record(Result* __restrict__ result, int score, uint64_t idx, uint32_t id, const fe& yc) {
    if (score > 0 && score > (int)c_eScoreMax) {
        uint32_t prev = atomicAdd(&result[score].found, 1u);
        if (prev == 0) {
            result[score].foundId = id;
            result[score].variant = 0;
            result[score].offset  = idx;
            for (int i = 0; i < 20; ++i) result[score].foundHash[i] = (uint8_t)(yc.v[i >> 3] >> (8 * (i & 7)));
        }
    }
}

// x's sign bit (bit 255 of the encoded key) from X and 1/Z.
__device__ __forceinline__ uint64_t sign_bit(const fe& X, const fe& zi) {
    fe x;
    fe_mul(x, X, zi);
    fe_canon(x, x);
    return x.v[0] & 1;
}

// ---------------------------------------------------------------- bit coins
// What follows the key in the address stream (word 4), from the key's
// big-endian words W[0..3] (sign bit included).
__device__ __forceinline__ uint64_t tail_word(const uint64_t W[4]) {
    const uint32_t kind = c_eKind;
    if (kind == 0) {                                     // Stellar: CRC16-XModem over 0x30 || key
        uint32_t crc = c_eTail0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            crc ^= (uint32_t)((W[i >> 3] >> (56 - 8 * (i & 7))) & 0xFF) << 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) crc = (crc & 0x8000) ? ((crc << 1) ^ 0x1021) : (crc << 1);
            crc &= 0xFFFF;
        }
        return ((uint64_t)(crc & 0xFF) << 56) | ((uint64_t)(crc >> 8) << 48);
    }
    if (kind == 1) {                                     // Algorand: the last 4 bytes of SHA-512/256(key)
        return (sha512_256_word3(W) & 0xFFFFFFFFull) << 32;
    }
    // MultiversX: bech32 polymod over the 52 data groups (key + 4 zero bits), then 6 zeros
    uint32_t chk = c_eTail0;
    #pragma unroll
    for (int k = 0; k < 58; ++k) {
        uint32_t v = 0;
        if (k < 52) {
            const int q = 5 * k, i = q >> 6, o = q & 63;
            const uint64_t hi = W[i], lo = i < 3 ? W[i + 1] : 0;
            v = (uint32_t)(((o ? (hi << o) | (lo >> (64 - o)) : hi)) >> 59);
        }
        const uint32_t top = chk >> 25;
        chk = ((chk & 0x1ffffff) << 5) ^ v;
        chk ^= (0u - (top & 1)) & 0x3b6a57b2u;
        chk ^= (0u - ((top >> 1) & 1)) & 0x26508e6du;
        chk ^= (0u - ((top >> 2) & 1)) & 0x1ea119fau;
        chk ^= (0u - ((top >> 3) & 1)) & 0x3d4233ddu;
        chk ^= (0u - ((top >> 4) & 1)) & 0x2a1462b3u;
    }
    chk ^= 1;
    return (uint64_t)(chk & 0x3FFFFFFFu) << 30;          // bits 4..33 of word 4 (0..3: the pad bits)
}

// Score = fixed chars before the first mismatching bit of the whole stream;
// words are only computed as far as everything before them matched.
__device__ __forceinline__ void bits_end_score(const fe& y, const fe& X, const fe& zi, uint64_t idx, uint32_t id,
                                               Result* __restrict__ result, uint32_t& sink)
{
    fe yc;
    fe_canon(yc, y);
    uint64_t W[4];
    W[0] = bswap64e(yc.v[0]); W[1] = bswap64e(yc.v[1]);
    sink ^= (uint32_t)W[0];
    if (!c_eScoreEnabled) return;
    int score = (int)c_eBase;
    uint64_t d = (W[0] ^ c_eT[0]) & c_eM[0];
    int w = 0;
    if (!d) { score += __popcll(c_eE[0]); w = 1; d = (W[1] ^ c_eT[1]) & c_eM[1]; }
    if (!d) {
        score += __popcll(c_eE[1]); w = 2;
        if (c_eM[2] | c_eM[3] | c_eM[4]) {
            W[2] = bswap64e(yc.v[2]);
            W[3] = bswap64e(yc.v[3] | (sign_bit(X, zi) << 63));
            d = (W[2] ^ c_eT[2]) & c_eM[2];
            if (!d) { score += __popcll(c_eE[2]); w = 3; d = (W[3] ^ c_eT[3]) & c_eM[3]; }
            if (!d) {
                score += __popcll(c_eE[3]); w = 4;
                if (c_eM[4]) d = (tail_word(W) ^ c_eT[4]) & c_eM[4];
                if (!d) score += __popcll(c_eE[4]);
            }
        }
    }
    if (d) {                                             // chars of word w that end before the first mismatch
        const int p = __clzll(d);
        score += __popcll(c_eE[w] & (p ? ~0ull << (64 - p) : 0ull));
    }
    record(result, score, idx, id, yc);
}

// ---------------------------------------------------------------- Solana
// N = the key as a 256-bit big-endian number (8 words): N mod 58^5 and N /= 58^5.
__device__ __forceinline__ uint32_t divmod_58_5(uint32_t w[8]) {
    const uint64_t m = 656356768ull;                     // 58^5
    uint64_t rem = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint64_t cur = (rem << 32) | w[i];
        w[i] = (uint32_t)(cur / m); rem = cur % m;
    }
    return (uint32_t)rem;
}

__device__ __forceinline__ void sol_end_score(const fe& y, const fe& X, const fe& zi, uint64_t idx, uint32_t id,
                                              Result* __restrict__ result, uint32_t& sink)
{
    fe yc;
    fe_canon(yc, y);
    const uint64_t top = bswap64e(yc.v[0]);
    sink ^= (uint32_t)top;
    if (!c_eScoreEnabled) return;
    if ((top >> 56) == 0) return;                        // leading zero byte: address starts with '1'
    const uint32_t ng = c_eGateCount;
    if (ng) {
        bool in = false;
        for (uint32_t r = 0; r < ng; ++r) in |= (top >= c_eGateLo[r]) & (top <= c_eGateHi[r]);
        if (!in) return;
    }
    uint32_t w[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint64_t be = bswap64e(yc.v[i]);
        w[2 * i] = (uint32_t)(be >> 32); w[2 * i + 1] = (uint32_t)be;
    }
    w[7] |= (uint32_t)sign_bit(X, zi) << 7;              // x's sign: the top bit of the last key byte
    const int k = (int)c_eSfxLen;
    uint8_t dg[44];                                      // digits, least significant first
    int score = 0;
    if (c_ePrefixFixed) {
        // All digits (prefix and suffix), as kernels_sol.cu's rare path.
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
            dg[L] = (uint8_t)rem;
            if (zero) { ++L; break; }
        }
        #pragma unroll 1
        for (int pos = 0; pos < 20 && pos < L; ++pos) {
            if (!c_eData1[pos]) continue;
            const char c = c_eB58[dg[L - 1 - pos]];
            if (c == (char)c_eData1[pos] || c == (char)c_eData2[pos]) ++score;
            else break;
        }
        if (score < (int)c_ePrefixFixed) { record(result, score, idx, id, yc); return; }
    } else {
        // Only the suffix: the last 5 (or 10) digits from N mod 58^5.
        uint32_t r = divmod_58_5(w);
        #pragma unroll
        for (int i = 0; i < 5; ++i) { dg[i] = (uint8_t)(r % 58); r /= 58; }
        if (k > 5) {
            r = divmod_58_5(w);
            #pragma unroll
            for (int i = 5; i < 10; ++i) { dg[i] = (uint8_t)(r % 58); r /= 58; }
        }
    }
    #pragma unroll 1
    for (int j = 0; j < k; ++j) {                        // suffix, left to right: char j = digit k-1-j
        if (!c_eSfx1[j]) continue;
        const char c = c_eB58[dg[k - 1 - j]];
        if (c == (char)c_eSfx1[j] || c == (char)c_eSfx2[j]) ++score;
        else break;
    }
    record(result, score, idx, id, yc);
}

// ---------------------------------------------------------------- step kernel
// kernels_sol.cu's seed_step, keeping X for the sign bit.
template <int W, bool BITS>
__global__ void end_step(Result* __restrict__ result, uint32_t count, uint32_t steps, uint64_t stepBase,
                         uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3, const niels* __restrict__ tab)
{
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    uint32_t sink = 0;
    fe X[SK], Y[SK], Z[SK], pre[SK];
    for (uint32_t s = 0; s < steps; ++s) {
        const uint64_t n0 = (stepBase + s) * (uint64_t)SK;
        #pragma unroll 1
        for (int c = 0; c < SK; ++c) {
            const uint64_t idx = ((uint64_t)id << 40) | (n0 + c);
            const uint64_t msg[4] = { m0, m1, m2, m3 + idx };
            uint64_t h[4], a[4];
            sha512_32_first(msg, h);
            ed_clamp(a, h);
            ge P;
            ge_scalarmult_base<W>(P, a, tab);
            X[c] = P.X; Y[c] = P.Y; Z[c] = P.Z;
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
            if (BITS) bits_end_score(y, X[c], zi, ((uint64_t)id << 40) | (n0 + c), id, result, sink);
            else      sol_end_score(y, X[c], zi, ((uint64_t)id << 40) | (n0 + c), id, result, sink);
        }
    }
    if (sink == 0xFFFFFFFFu && c_eScoreMax == 0xFF) result[0].offset = sink;   // keep the work real
}

// ---------------------------------------------------------------- host API
template <int W> static void launch(bool bits, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                                    const uint64_t master[4], uint32_t blockSize, cudaStream_t stream) {
    const uint32_t grid = (count + blockSize - 1) / blockSize;
    const niels* tab = (const niels*)solTableDevice();
    if (bits)
        end_step<W, true><<<grid, blockSize, 0, stream>>>(d_result, count, steps, stepBase,
            master[0], master[1], master[2], master[3], tab);
    else
        end_step<W, false><<<grid, blockSize, 0, stream>>>(d_result, count, steps, stepBase,
            master[0], master[1], master[2], master[3], tab);
}

void endLaunchStep(bool bits, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                   const uint64_t master[4], uint32_t blockSize, cudaStream_t stream) {
    switch (solWindowBits()) {
        case 16: launch<16>(bits, d_result, count, steps, stepBase, master, blockSize, stream); break;
        case 14: launch<14>(bits, d_result, count, steps, stepBase, master, blockSize, stream); break;
        case 12: launch<12>(bits, d_result, count, steps, stepBase, master, blockSize, stream); break;
        default: launch<10>(bits, d_result, count, steps, stepBase, master, blockSize, stream); break;
    }
}

static const void* kernel(bool bits) {
    switch (solWindowBits()) {
        case 16: return bits ? (const void*)end_step<16, true> : (const void*)end_step<16, false>;
        case 14: return bits ? (const void*)end_step<14, true> : (const void*)end_step<14, false>;
        case 12: return bits ? (const void*)end_step<12, true> : (const void*)end_step<12, false>;
        default: return bits ? (const void*)end_step<10, true> : (const void*)end_step<10, false>;
    }
}

int endStepBlocksPerSM(bool bits, uint32_t blockSize) {
    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel(bits), (int)blockSize, 0);
    return blocks;
}

uint32_t endStepMaxBlockSize(bool bits) {
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, kernel(bits));
    return (uint32_t)attr.maxThreadsPerBlock & ~31u;
}

static void uploadCommon(uint8_t scoreMax, bool enabled) {
    cudaMemcpyToSymbol(c_eScoreMax, &scoreMax, 1);
    uint8_t en = enabled ? 1 : 0;
    cudaMemcpyToSymbol(c_eScoreEnabled, &en, 1);
}

void endUploadSol(const uint8_t data1[20], const uint8_t data2[20], const uint8_t sfx1[10], const uint8_t sfx2[10],
                  uint32_t sfxLen, uint32_t prefixFixed, const uint64_t* gateLo, const uint64_t* gateHi,
                  uint32_t gateCount, uint8_t scoreMax, bool enabled) {
    cudaMemcpyToSymbol(c_eData1, data1, 20);
    cudaMemcpyToSymbol(c_eData2, data2, 20);
    cudaMemcpyToSymbol(c_eSfx1, sfx1, 10);
    cudaMemcpyToSymbol(c_eSfx2, sfx2, 10);
    cudaMemcpyToSymbol(c_eSfxLen, &sfxLen, sizeof(sfxLen));
    cudaMemcpyToSymbol(c_ePrefixFixed, &prefixFixed, sizeof(prefixFixed));
    if (gateCount > 128) gateCount = 128;
    if (gateCount) {
        cudaMemcpyToSymbol(c_eGateLo, gateLo, gateCount * sizeof(uint64_t));
        cudaMemcpyToSymbol(c_eGateHi, gateHi, gateCount * sizeof(uint64_t));
    }
    cudaMemcpyToSymbol(c_eGateCount, &gateCount, sizeof(gateCount));
    uploadCommon(scoreMax, enabled);
}

void endUploadBits(const uint64_t target[5], const uint64_t mask[5], const uint64_t ends[5], uint32_t base,
                   uint32_t kind, uint32_t tail0, uint8_t scoreMax, bool enabled) {
    cudaMemcpyToSymbol(c_eT, target, 5 * sizeof(uint64_t));
    cudaMemcpyToSymbol(c_eM, mask, 5 * sizeof(uint64_t));
    cudaMemcpyToSymbol(c_eE, ends, 5 * sizeof(uint64_t));
    cudaMemcpyToSymbol(c_eBase, &base, sizeof(base));
    cudaMemcpyToSymbol(c_eKind, &kind, sizeof(kind));
    cudaMemcpyToSymbol(c_eTail0, &tail0, sizeof(tail0));
    uploadCommon(scoreMax, enabled);
}

void endUpdateScoreMax(uint8_t scoreMax) {
    cudaMemcpyToSymbol(c_eScoreMax, &scoreMax, 1);
}
