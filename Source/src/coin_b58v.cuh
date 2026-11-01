// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: Base58Check coins with a non-zero version byte, included by
// kernels.cu after coin_btc.cuh and coin_eth.cuh.
//   Litecoin L... (0x30) and Dogecoin D... (0x1E): hash160 of the compressed key, like BTC
//   Tron T... (0x41): the last 20 bytes of keccak256(x || y), like ETH
// The address is Base58 of V = version || hash20 || checksum (25 bytes). With a
// non-zero version byte it is always exactly 34 digits, position 0 is fixed by
// the version (T/L/D for these three), and the checksum touches the last
// positions exactly as for BTC (see coin_btc.cuh), so the same rules apply:
// patterns fixing a position >= 26 run the CS kernel variant.
// BTC itself keeps its own code in coin_btc.cuh (version 0, 6-word math).
// ============================================================================
#pragma once

// The version byte (0x30 LTC, 0x1E DOGE, 0x41 TRX) lives in d_scoreData2[0]:
// no scoring code ever reads that slot (position 0 is never compared), and a
// new __constant__ would shift the constant-memory layout of every other
// coin's kernel. The dispatcher sets it.
#define d_b58version (d_scoreData2[0])

// Divide a 7 x uint32 big-endian bignum by 58, return the remainder.
__device__ __forceinline__ uint32_t bignum7_div58(uint32_t n[7]) {
    uint64_t carry = 0;
    for (int i = 0; i < 7; i++) {
        uint64_t cur = (carry << 32) | (uint64_t)n[i];
        n[i] = (uint32_t)(cur / 58);
        carry = cur % 58;
    }
    return (uint32_t)carry;
}

// Real Base58Check checksum: the first word of SHA256(SHA256(version || hash20)).
// h[0..4] = hash20 as big-endian words.
__device__ __forceinline__ uint32_t b58check_checksum_v(uint32_t ver, const uint32_t h[5]) {
    uint32_t w[16], st[8];
    w[0] = (ver << 24) | (h[0] >> 8);
    w[1] = (h[0] << 24) | (h[1] >> 8);
    w[2] = (h[1] << 24) | (h[2] >> 8);
    w[3] = (h[2] << 24) | (h[3] >> 8);
    w[4] = (h[3] << 24) | (h[4] >> 8);
    w[5] = (h[4] << 24) | 0x00800000U;
    #pragma unroll
    for (int i = 6; i < 15; ++i) w[i] = 0;
    w[15] = 21 * 8;
    sha256_block_iv(w, st);
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = st[i];
    w[8] = 0x80000000U;
    #pragma unroll
    for (int i = 9; i < 15; ++i) w[i] = 0;
    w[15] = 32 * 8;
    sha256_block_iv(w, st);
    return st[0];
}

// V = version || hash20 || checksum (or 0) as 7 big-endian words.
template <bool CS>
__device__ __forceinline__ void load_b58v(const uint8_t h[20], uint32_t n[7]) {
    n[0] = d_b58version;
    #pragma unroll
    for (int w = 0; w < 5; ++w)
        n[w + 1] = ((uint32_t)h[4*w] << 24) | ((uint32_t)h[4*w + 1] << 16) |
                   ((uint32_t)h[4*w + 2] << 8) | (uint32_t)h[4*w + 3];
    n[6] = CS ? b58check_checksum_v(n[0], n + 1) : 0u;
}

__device__ __forceinline__ void record_b58v(
    int score, const uint8_t h[20], uint32_t variant, uint32_t id, uint64_t offset,
    Result* __restrict__ result)
{
    if (score > 0 && score > (int)d_scoreMax) {
        uint32_t prev = atomicAdd(&result[score].found, 1u);
        if (prev == 0) {
            result[score].foundId  = id;
            result[score].variant  = variant;
            result[score].offset   = offset;
            for (int i = 0; i < 20; ++i)
                result[score].foundHash[i] = h[i];
        }
    }
}

// Early-exit scoring from the end of the address (as score_and_record_b58):
// iteration i produces position 33 - i; d_lastIter = 33 - smallest fixed
// position >= 1. Position 0 is fixed by the version byte and counts if the
// pattern fixes it.
template <bool CS>
__device__ __forceinline__ void score_and_record_b58v(
    const uint8_t h[20], uint32_t variant, uint32_t id, uint64_t offset,
    Result* __restrict__ result)
{
    uint32_t n[7];
    load_b58v<CS>(h, n);
    int score = d_scoreData1[0] ? 1 : 0;
    const int lastIter = (int)d_lastIter;
    for (int i = 0; i <= lastIter; ++i) {
        const uint8_t digit = (uint8_t)bignum7_div58(n);
        const int pos = 33 - i;
        const uint8_t want1 = d_scoreData1[pos];
        if (want1 != 0) {
            const char c = d_b58chars[digit];
            if (c == (char)want1 || c == (char)d_scoreData2[pos]) ++score;
            else break;
        }
    }
    record_b58v(score, h, variant, id, offset, result);
}

// Prefix patterns, only for hashes inside the gate: score from the START of
// the pattern (as score_prefix_b58), loops rolled to keep registers down.
template <bool CS>
__device__ __forceinline__ void score_prefix_b58v(
    const uint8_t h[20], uint32_t variant, uint32_t id, uint64_t offset,
    Result* __restrict__ result)
{
    uint32_t n[7];
    load_b58v<CS>(h, n);
    uint8_t digits[34];                   // digits[pos] = Base58 digit at address position pos
    #pragma unroll 1
    for (int i = 0; i < 34; ++i)
        digits[33 - i] = (uint8_t)bignum7_div58(n);
    int score = d_scoreData1[0] ? 1 : 0;
    const int k = (int)d_prefixLen;
    #pragma unroll 1
    for (int pos = 1; pos <= k; ++pos) {
        const char c = d_b58chars[digits[pos]];
        if (c == (char)d_scoreData1[pos] || c == (char)d_scoreData2[pos]) ++score;
        else break;
    }
    record_b58v(score, h, variant, id, offset, result);
}

// A queued hash (passed the pre-filter): checksum and score it as usual.
struct B58vCsScorer {
    static __device__ __forceinline__ void score(const uint8_t h[20], uint32_t variant, uint32_t id,
                                                 uint64_t offset, Result* __restrict__ result)
    { score_and_record_b58v<true>(h, variant, id, offset, result); }
};

// Hash + score one EC point's 6 addresses. KECCAK = Tron (x || y and
// x || (p - y), as ETH); otherwise hash160 of the compressed key (as BTC).
// The gate (d_gateCount ranges on the top 64 bits of the hash) is the prefix
// filter: pure prefix patterns (d_prefixLen > 0) score from the start;
// patterns with a fixed leading run plus more fixed chars use the gate as a
// prefilter and score from the end; with no fixed leading run there's no gate.
template <bool KECCAK, bool CS>
__device__ __noinline__ void hash_and_score_b58v(
    const FieldElement x, const FieldElement y,
    uint64_t offset, uint32_t id, Result* __restrict__ result)
{
    const uint32_t odd = (uint32_t)(y.limbs[0] & 1);
    FieldElement ny;
    if (KECCAK) {
        FieldElement zero;
        zero.limbs[0] = 0; zero.limbs[1] = 0; zero.limbs[2] = 0; zero.limbs[3] = 0;
        field_sub(&zero, &y, &ny);                // -y = p - y
    }
    uint32_t sink = 0;
    FieldElement xm = x;
    // Checksum patterns with the pre-filter on (uniform): filter, then queue (coin_btc.cuh).
    const bool queued = CS && b58_prefilter_on(d_scoreData1[0] ? 1 : 0);
    #pragma unroll 1
    for (uint32_t m = 0; m < 3; ++m) {
        if (m == 1)      field_mul(&x, &d_beta, &xm);
        else if (m == 2) field_mul(&x, &d_beta2, &xm);
        #pragma unroll 1
        for (uint32_t neg = 0; neg < 2; ++neg) {
            uint8_t out[20];
            if (KECCAK) keccak256_eth_address(&xm, neg ? &ny : &y, out);
            else        hash160_btc_xpar(&xm, odd ^ neg, out);
            const uint32_t variant = m + 3 * neg;
#ifdef VANITY_DEBUG_HITS
            debug_hit(out, variant, id, offset);
#endif
            sink ^= (uint32_t)out[0] | ((uint32_t)out[1] << 8) | ((uint32_t)out[2] << 16) | ((uint32_t)out[3] << 24);
            if (d_scoreEnabled) {
                if (d_prefixLen) {
                    if (prefix_gate(out)) score_prefix_b58v<CS>(out, variant, id, offset, result);
                } else if (CS && queued) {
                    uint32_t n[7];
                    load_b58v<false>(out, n);
                    const bool cand = (d_gateCount == 0 || prefix_gate(out)) && b58_pos27_possible<7>(n);
                    csq_push<B58vCsScorer>(cand, n + 1, variant, offset, id, result);
                } else if (d_gateCount == 0 || prefix_gate(out)) {
                    score_and_record_b58v<CS>(out, variant, id, offset, result);
                }
            }
        }
    }

    // Benchmark-mode guard, as in hash_and_score_btc.
    if (sink == 0xFFFFFFFFu && d_scoreMax == 0xFF) result[0].offset = sink;
}

template <bool KECCAK, bool CS>
struct B58vCoinT {
    static __device__ __forceinline__ void hash_and_score(
        const FieldElement& x, const FieldElement& y,
        uint64_t offset, uint32_t id, Result* __restrict__ result)
    { hash_and_score_b58v<KECCAK, CS>(x, y, offset, id, result); }
    // Start / end of a step launch: the checksum queue (CS only).
    static __device__ __forceinline__ void begin() { if (CS) csq_begin(); }
    static __device__ __forceinline__ void finish(uint32_t id, Result* __restrict__ result)
    { if (CS) csq_finish<B58vCsScorer>(id, result); }
};
using B58vH160Coin   = B58vCoinT<false, false>;   // Litecoin, Dogecoin
using B58vH160CsCoin = B58vCoinT<false, true>;
using TrxCoin        = B58vCoinT<true, false>;    // Tron
using TrxCsCoin      = B58vCoinT<true, true>;
