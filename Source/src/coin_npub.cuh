// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: Nostr public keys (npub1..., NIP-19) device code, included by
// kernels.cu. An npub is bech32 "npub" of the 32-byte x-only public key
// (BIP340): 52 data chars of 5 bits, big-endian (char i = bits [5i, 5i+5) of x
// from the top; char 51 = x's last bit + 4 zero bits), then 6 checksum chars.
// No hash: each point of the walk gives 3 npubs, x, beta*x and beta^2*x
// (P, phi(P), phi^2(P); a negation keeps x, so it adds nothing). The pattern is
// a 256-bit mask / value over x, tested top limb first (almost every x stops
// there). Patterns that fix checksum chars (the address end) also run the
// bech32 checksum, only for x that match every fixed data char.
// Only exact matches are reported (score = the pattern's fixed chars).
// ============================================================================
#pragma once

// The pattern lives in the BTC prefix-gate slots, which npub never uses (a new
// __constant__ would shift the constant layout of every kernel); the
// dispatcher sets them (uploadNpubPattern).
#define d_npubMask(l)   (d_gateLo[(l)])     // l = 0..3: x's limbs, little-endian
#define d_npubValue(l)  (d_gateHi[(l)])
#define d_npubChkInit   (d_gateLo[4])       // polymod state after the hrp "npub"
#define d_npubChkTarget (d_gateLo[5])       // the 6 checksum chars, first char in bits 29..25
#define d_npubChkMask   (d_gateHi[4])       // 31 at every fixed checksum char
#define d_npubTarget    (d_gateCount)       // fixed chars: the score of a match

// Data char i (0..51) of x.
__device__ __forceinline__ uint32_t npub_char(const FieldElement& x, int i) {
    const int lo = 251 - 5 * i;                       // the char's lowest bit, counted from x's bit 0
    if (lo < 0) return (uint32_t)(x.limbs[0] & 1) << 4;
    const int l = lo >> 6, sh = lo & 63;
    uint64_t v = x.limbs[l] >> sh;
    if (sh > 59) v |= x.limbs[l + 1] << (64 - sh);
    return (uint32_t)v & 31u;
}

// bech32 (BIP173) checksum of the 52 data chars, from d_npubChkInit.
__device__ __forceinline__ uint32_t npub_checksum(const FieldElement& x) {
    uint32_t chk = (uint32_t)d_npubChkInit;
    #pragma unroll
    for (int i = 0; i < 58; ++i) {
        const uint32_t v = i < 52 ? npub_char(x, i) : 0u;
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

// A full match: record it (score = the fixed chars; the host derives the whole
// npub from the key, foundHash = x's top 20 bytes = data chars 0..31).
__device__ __noinline__ void npub_record(const FieldElement& x, uint32_t variant, uint32_t id, uint64_t offset,
                                         Result* __restrict__ result) {
    const uint32_t score = d_npubTarget;
    if (atomicAdd(&result[score].found, 1u) == 0) {
        result[score].foundId = id;
        result[score].variant = variant;
        result[score].offset  = offset;
        for (int i = 0; i < 20; ++i)
            result[score].foundHash[i] = (uint8_t)(x.limbs[3 - (i >> 3)] >> (56 - 8 * (i & 7)));
    }
}

template <bool Checksum>
__device__ __forceinline__ void npub_test(const FieldElement& x, uint32_t variant, uint32_t id, uint64_t offset,
                                          Result* __restrict__ result) {
    if ((x.limbs[3] & d_npubMask(3)) != d_npubValue(3) || !d_scoreEnabled) return;
    if ((x.limbs[2] & d_npubMask(2)) != d_npubValue(2) ||
        (x.limbs[1] & d_npubMask(1)) != d_npubValue(1) ||
        (x.limbs[0] & d_npubMask(0)) != d_npubValue(0)) return;
    if (Checksum && ((npub_checksum(x) ^ (uint32_t)d_npubChkTarget) & (uint32_t)d_npubChkMask)) return;
    npub_record(x, variant, id, offset, result);
}

// The 3 npubs of a point: x, beta*x, and beta^2*x = -x - beta*x (beta^2 + beta + 1 = 0
// mod p: an add and a negation instead of a multiply).
template <bool Checksum>
__device__ __forceinline__ void hash_and_score_npub(
    const FieldElement& x, uint64_t offset, uint32_t id, Result* __restrict__ result)
{
    FieldElement bx, b2x, zero;
    npub_test<Checksum>(x, 0, id, offset, result);
    field_mul(&x, &d_beta, &bx);
    npub_test<Checksum>(bx, 1, id, offset, result);
    for (int l = 0; l < 4; ++l) zero.limbs[l] = 0;
    field_add(&x, &bx, &b2x);
    field_sub(&zero, &b2x, &b2x);
    npub_test<Checksum>(b2x, 2, id, offset, result);
    // Benchmark-mode guard (as in hash_and_score_btc): keeps the work when nothing is scored.
    if ((bx.limbs[0] ^ b2x.limbs[0]) == 0xFFFFFFFFFFFFFFFFull && d_scoreMax == 0xFF) result[0].offset = 1;
}

template <bool Checksum>
struct NpubCoinT : NoStepHooks {
    static constexpr bool kNeedsY = false;            // x is all an npub needs (the walk skips y but for the center)
    static __device__ __forceinline__ void hash_and_score(
        const FieldElement& x, const FieldElement&, uint64_t offset, uint32_t id, Result* __restrict__ result)
    { hash_and_score_npub<Checksum>(x, offset, id, result); }
};
using NpubCoin = NpubCoinT<false>;
using NpubChecksumCoin = NpubCoinT<true>;
