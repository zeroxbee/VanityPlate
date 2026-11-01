// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: Bitcoin SegWit P2WPKH (bc1q...) device code, included by kernels.cu.
// Same hash160 of the compressed key as legacy BTC (coin_btc.cuh), encoded as
// bech32: "bc1" + "q" (witness version 0) + 32 chars of 5 bits each of hash160,
// in order, + 6 checksum chars. So address char 4 + i is bits [5i, 5i+5) of
// hash160 (big-endian bit order): scoring is a plain 5-bit compare per fixed
// char, no Base58 division and no gate. Patterns that fix checksum chars run
// the checksum variant at the end of this file (vanity_step_bc1q_cs). Cosmos
// (ATOM) addresses have the same 32 data chars and run the same kernels.
// ============================================================================
#pragma once

// Scoring (shared d_scoreData1/2 in kernels.cu): for data char i = 0..31,
// d_scoreData1[i] != 0 if the pattern fixes it, d_scoreData2[i] = its 5-bit
// value. Score = number of fixed chars that match (anywhere, like ETH).
__device__ __forceinline__ void score_and_record_bc1q(
    const uint8_t out[20], uint32_t variant, uint32_t id, uint64_t offset,
    Result* __restrict__ result)
{
    int score = 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        if (d_scoreData1[i]) {                    // uniform: the same for the whole warp
            const int bit = 5 * i, b = bit >> 3;
            const uint32_t two = ((uint32_t)out[b] << 8) | (b + 1 < 20 ? (uint32_t)out[b + 1] : 0u);
            const uint32_t v = (two >> (11 - (bit & 7))) & 31u;
            if (v == d_scoreData2[i]) ++score;
        }
    }
    if (score > 0 && score > (int)d_scoreMax) {
        uint32_t prev = atomicAdd(&result[score].found, 1u);
        if (prev == 0) {
            result[score].foundId = id;
            result[score].variant = variant;
            result[score].offset  = offset;
            for (int i = 0; i < 20; ++i)
                result[score].foundHash[i] = out[i];
        }
    }
}

// Hash + score one EC point's 6 addresses (same structure as
// hash_and_score_btc: variants 0..2 = P, phi(P), phi^2(P); 3..5 their
// negations, which only flip the compressed key's 02/03 prefix).
__device__ __noinline__ void hash_and_score_bc1q(
    const FieldElement x, const FieldElement y,
    uint64_t offset, uint32_t id, Result* __restrict__ result)
{
    const uint32_t odd = (uint32_t)(y.limbs[0] & 1);
    uint32_t sink = 0;
    FieldElement xm = x;
    #pragma unroll 1
    for (uint32_t m = 0; m < 3; ++m) {
        if (m == 1)      field_mul(&x, &d_beta, &xm);
        else if (m == 2) field_mul(&x, &d_beta2, &xm);
        #pragma unroll 1
        for (uint32_t neg = 0; neg < 2; ++neg) {
            uint8_t out[20];
            hash160_btc_xpar(&xm, odd ^ neg, out);
            const uint32_t variant = m + 3 * neg;
#ifdef VANITY_DEBUG_HITS
            debug_hit(out, variant, id, offset);
#endif
            sink ^= (uint32_t)out[0] | ((uint32_t)out[1] << 8) | ((uint32_t)out[2] << 16) | ((uint32_t)out[3] << 24);
            if (d_scoreEnabled) score_and_record_bc1q(out, variant, id, offset, result);
        }
    }

    // Benchmark-mode guard, as in hash_and_score_btc.
    if (sink == 0xFFFFFFFFu && d_scoreMax == 0xFF) result[0].offset = sink;
}

struct Bc1qCoin : NoStepHooks {
    static __device__ __forceinline__ void hash_and_score(
        const FieldElement& x, const FieldElement& y,
        uint64_t offset, uint32_t id, Result* __restrict__ result)
    { hash_and_score_bc1q(x, y, offset, id, result); }
};

// ---------------------------------------------------------------- checksum variant
// Patterns that fix checksum chars (the address end): the bech32 checksum per
// address, once all fixed data chars matched. Its data lives in the BTC
// prefix-gate slots, which bc1q / Cosmos never use (a new __constant__ would
// shift the constant layout of every kernel); the dispatcher sets them.
#define d_bechInit      (d_gateLo[0])   // polymod state after the hrp (and bc1q's witness version 0)
#define d_bechTarget    (d_gateLo[1])   // the 6 checksum chars' 5-bit values, first char in bits 29..25
#define d_bechMask      (d_gateHi[0])   // 31 at every fixed checksum char
#define d_bechDataFixed (d_gateCount)   // fixed data chars

// bech32 (BIP173) checksum of the 32 data groups of hash160, from d_bechInit.
__device__ __forceinline__ uint32_t bech32_checksum_h160(const uint8_t out[20]) {
    uint32_t chk = (uint32_t)d_bechInit;
    #pragma unroll
    for (int i = 0; i < 38; ++i) {
        uint32_t v = 0;
        if (i < 32) {
            const int bit = 5 * i, b = bit >> 3;
            const uint32_t two = ((uint32_t)out[b] << 8) | (b + 1 < 20 ? (uint32_t)out[b + 1] : 0u);
            v = (two >> (11 - (bit & 7))) & 31u;
        }
        const uint32_t top = chk >> 25;
        chk = ((chk & 0x1ffffff) << 5) ^ v;
        chk ^= (0u - (top & 1)) & 0x3b6a57b2u;
        chk ^= (0u - ((top >> 1) & 1)) & 0x26508e6du;
        chk ^= (0u - ((top >> 2) & 1)) & 0x1ea119fau;
        chk ^= (0u - ((top >> 3) & 1)) & 0x3d4233ddu;
        chk ^= (0u - ((top >> 4) & 1)) & 0x2a1462b3u;
    }
    return chk ^ 1;
}

// As score_and_record_bc1q, plus the fixed checksum chars that match (counted
// only once every fixed data char matched: the checksum costs ~a fifth of an
// address, so mixed patterns only pay for it on the rare full data matches).
__device__ __forceinline__ void score_and_record_bc1q_cs(
    const uint8_t out[20], uint32_t variant, uint32_t id, uint64_t offset,
    Result* __restrict__ result)
{
    int score = 0;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        if (d_scoreData1[i]) {
            const int bit = 5 * i, b = bit >> 3;
            const uint32_t two = ((uint32_t)out[b] << 8) | (b + 1 < 20 ? (uint32_t)out[b + 1] : 0u);
            const uint32_t v = (two >> (11 - (bit & 7))) & 31u;
            if (v == d_scoreData2[i]) ++score;
        }
    }
    if (score == (int)d_bechDataFixed) {
        const uint32_t mask = (uint32_t)d_bechMask;
        const uint32_t diff = (bech32_checksum_h160(out) ^ (uint32_t)d_bechTarget) & mask;
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            const uint32_t m = 31u << (5 * (5 - c));
            if ((mask & m) && !(diff & m)) ++score;
        }
    }
    if (score > 0 && score > (int)d_scoreMax) {
        uint32_t prev = atomicAdd(&result[score].found, 1u);
        if (prev == 0) {
            result[score].foundId = id;
            result[score].variant = variant;
            result[score].offset  = offset;
            for (int i = 0; i < 20; ++i)
                result[score].foundHash[i] = out[i];
        }
    }
}

__device__ __noinline__ void hash_and_score_bc1q_cs(
    const FieldElement x, const FieldElement y,
    uint64_t offset, uint32_t id, Result* __restrict__ result)
{
    const uint32_t odd = (uint32_t)(y.limbs[0] & 1);
    uint32_t sink = 0;
    FieldElement xm = x;
    #pragma unroll 1
    for (uint32_t m = 0; m < 3; ++m) {
        if (m == 1)      field_mul(&x, &d_beta, &xm);
        else if (m == 2) field_mul(&x, &d_beta2, &xm);
        #pragma unroll 1
        for (uint32_t neg = 0; neg < 2; ++neg) {
            uint8_t out[20];
            hash160_btc_xpar(&xm, odd ^ neg, out);
            const uint32_t variant = m + 3 * neg;
            sink ^= (uint32_t)out[0] | ((uint32_t)out[1] << 8) | ((uint32_t)out[2] << 16) | ((uint32_t)out[3] << 24);
            if (d_scoreEnabled) score_and_record_bc1q_cs(out, variant, id, offset, result);
        }
    }
    if (sink == 0xFFFFFFFFu && d_scoreMax == 0xFF) result[0].offset = sink;
}

struct Bc1qChecksumCoin : NoStepHooks {
    static __device__ __forceinline__ void hash_and_score(
        const FieldElement& x, const FieldElement& y,
        uint64_t offset, uint32_t id, Result* __restrict__ result)
    { hash_and_score_bc1q_cs(x, y, offset, id, result); }
};
