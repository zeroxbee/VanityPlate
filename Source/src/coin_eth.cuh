// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: Ethereum device code, included by kernels.cu.
// address = last 20 bytes of keccak256(x || y), nibble-mask scoring.
// ============================================================================
#pragma once

// Keccak-f[1600]: keccak.cuh (shared with the Monero end-pattern kernel).
#include "keccak.cuh"

// ============================================================================
// Device helper: 64-bit byte swap using __byte_perm
// ============================================================================
__device__ __forceinline__ uint64_t bswap64(uint64_t x) {
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    lo = __byte_perm(lo, 0, 0x0123);
    hi = __byte_perm(hi, 0, 0x0123);
    return ((uint64_t)lo << 32) | hi;
}

// ============================================================================
// Specialized Keccak-256 for exactly 64-byte pubkey input (two FieldElements).
// Eliminates pubkey[64], padded[136], hash[32] temp arrays.
// XORs byte-swapped field limbs directly into keccak state.
// Returns only the last 20 bytes (ETH address) directly.
// ============================================================================
__device__ __forceinline__ void keccak256_eth_address(
    const FieldElement* x, const FieldElement* y, uint8_t addr[20])
{
    uint64_t state[25];
    #pragma unroll
    for (int i = 0; i < 25; i++) state[i] = 0;

    // Absorb X coordinate (32 bytes big-endian → 4 LE lanes)
    // Big-endian: limbs[3] is MSB → goes to lane 0
    state[0] = bswap64(x->limbs[3]);
    state[1] = bswap64(x->limbs[2]);
    state[2] = bswap64(x->limbs[1]);
    state[3] = bswap64(x->limbs[0]);

    // Absorb Y coordinate (32 bytes big-endian → 4 LE lanes)
    state[4] = bswap64(y->limbs[3]);
    state[5] = bswap64(y->limbs[2]);
    state[6] = bswap64(y->limbs[1]);
    state[7] = bswap64(y->limbs[0]);

    // Keccak padding for 64 bytes in rate=136:
    // byte[64] = 0x01, byte[135] = 0x80
    // byte 64 is in lane 8 at byte offset 0 → XOR lane 8 with 0x01
    // byte 135 is in lane 16 at byte offset 7 → XOR lane 16 with 0x80ULL << 56
    state[8]  ^= 0x01ULL;
    state[16] ^= 0x8000000000000000ULL;

    // Keccak-f[1600] permutation
    secp256k1_gpu::keccak_f1600(state);

    // Squeeze: ETH address = last 20 bytes of hash = bytes[12..31]
    // hash bytes [0..31] come from state[0..3] in LE order
    // bytes[12..15] = state[1] bytes 4..7 (upper 4 bytes of lane 1)
    // bytes[16..23] = state[2] all 8 bytes
    // bytes[24..31] = state[3] all 8 bytes
    uint64_t s1 = state[1], s2 = state[2], s3 = state[3];

    // Extract bytes directly without intermediate hash[32]
    addr[0]  = (uint8_t)(s1 >> 32);
    addr[1]  = (uint8_t)(s1 >> 40);
    addr[2]  = (uint8_t)(s1 >> 48);
    addr[3]  = (uint8_t)(s1 >> 56);
    #pragma unroll
    for (int b = 0; b < 8; b++) addr[4 + b]  = (uint8_t)(s2 >> (b * 8));
    #pragma unroll
    for (int b = 0; b < 8; b++) addr[12 + b] = (uint8_t)(s3 >> (b * 8));
}

// ============================================================================
// Device helper: score one ETH address against the nibble pattern
// ============================================================================
__device__ __forceinline__ void score_and_record_eth(
    const uint8_t out[20], uint32_t variant, uint32_t id, uint64_t offset,
    Result* __restrict__ result)
{
    int score = 0;
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        if (d_scoreData1[i] > 0 && (out[i] & d_scoreData1[i]) == d_scoreData2[i])
            ++score;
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

// ============================================================================
// Device helper: hash + score one EC point (6 addresses)
// Hashes the 6 addresses sharing this point's EC work:
//   variant 0: P = (x, y)      1: phi(P) = (beta*x, y)      2: phi^2(P) = (beta^2*x, y)
//   variant 3: -P = (x, p-y)   4: -phi(P) = (beta*x, p-y)   5: -phi^2(P) = (beta^2*x, p-y)
// Each address is scored right after its keccak, so out[] dies early.
// offset = the point's key offset within thread id (see printResult).
// The loops are deliberately not unrolled: one copy of keccak serves all six,
// and __noinline__ keeps a single copy for the step kernel's two call sites.
// ============================================================================
__device__ __noinline__ void hash_and_score_eth(
    const FieldElement x, const FieldElement y,
    uint64_t offset, uint32_t id, Result* __restrict__ result)
{
    FieldElement zero, ny;
    zero.limbs[0] = 0; zero.limbs[1] = 0; zero.limbs[2] = 0; zero.limbs[3] = 0;
    field_sub(&zero, &y, &ny);                    // -y = p - y
    uint32_t sink = 0;
    FieldElement xm = x;
    #pragma unroll 1
    for (uint32_t m = 0; m < 3; ++m) {
        if (m == 1)      field_mul(&x, &d_beta, &xm);
        else if (m == 2) field_mul(&x, &d_beta2, &xm);
        #pragma unroll 1
        for (uint32_t neg = 0; neg < 2; ++neg) {
            uint8_t out[20];
            keccak256_eth_address(&xm, neg ? &ny : &y, out);
            const uint32_t variant = m + 3 * neg;
#ifdef VANITY_DEBUG_HITS
            debug_hit(out, variant, id, offset);
#endif
            sink ^= (uint32_t)out[0] | ((uint32_t)out[1] << 8) | ((uint32_t)out[2] << 16) | ((uint32_t)out[3] << 24);
            if (d_scoreEnabled) score_and_record_eth(out, variant, id, offset, result);
        }
    }

    // Benchmark-mode guard: in -0 mode no hash is ever scored, and the
    // compiler may then skip computing them. Folding every hash into `sink`
    // and storing it under a condition the compiler can't rule out keeps the
    // work real. The condition never holds in practice (d_scoreMax <= 40).
    if (sink == 0xFFFFFFFFu && d_scoreMax == 0xFF) result[0].offset = sink;
}

struct EthCoin : NoStepHooks {
    static __device__ __forceinline__ void hash_and_score(
        const FieldElement& x, const FieldElement& y,
        uint64_t offset, uint32_t id, Result* __restrict__ result)
    { hash_and_score_eth(x, y, offset, id, result); }
};
