// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
// ============================================================================
// 4-way parallel Keccak-256 using AVX2
//
// Processes 4 independent 64-byte inputs simultaneously.
// Each __m256i holds 4 corresponding 64-bit state words from 4 hashes.
// ============================================================================

#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace keccak_avx2 {

// Keccak round constants
static const uint64_t RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808AULL,
    0x8000000080008000ULL, 0x000000000000808BULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008AULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000AULL,
    0x000000008000808BULL, 0x800000000000008BULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800AULL, 0x800000008000000AULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

// Rotation offsets for rho step
static const int ROT[25] = {
     0,  1, 62, 28, 27,
    36, 44,  6, 55, 20,
     3, 10, 43, 25, 39,
    41, 45, 15, 21,  8,
    18,  2, 61, 56, 14
};

// AVX2 64-bit rotate left (no native instruction in AVX2)
static inline __m256i rotl64_avx2(__m256i x, int n) {
    if (n == 0) return x;
    return _mm256_or_si256(_mm256_slli_epi64(x, n), _mm256_srli_epi64(x, 64 - n));
}

// Keccak-f[1600] on 4 parallel states
// state[25] where each __m256i = 4 × uint64_t (one per hash)
static inline void keccak_f1600_x4(__m256i state[25]) {
    for (int round = 0; round < 24; round++) {
        // θ (theta)
        __m256i C[5], D[5];
        for (int x = 0; x < 5; x++)
            C[x] = _mm256_xor_si256(_mm256_xor_si256(state[x], state[x+5]),
                   _mm256_xor_si256(_mm256_xor_si256(state[x+10], state[x+15]), state[x+20]));

        for (int x = 0; x < 5; x++) {
            D[x] = _mm256_xor_si256(C[(x+4)%5], rotl64_avx2(C[(x+1)%5], 1));
            for (int y = 0; y < 25; y += 5)
                state[y+x] = _mm256_xor_si256(state[y+x], D[x]);
        }

        // ρ (rho) + π (pi)
        __m256i B[25];
        static const int PI[25] = {0,10,20,5,15,16,1,11,21,6,7,17,2,12,22,23,8,18,3,13,14,24,9,19,4};
        for (int i = 0; i < 25; i++)
            B[PI[i]] = rotl64_avx2(state[i], ROT[i]);

        // χ (chi)
        for (int y = 0; y < 25; y += 5) {
            for (int x = 0; x < 5; x++) {
                state[y+x] = _mm256_xor_si256(B[y+x],
                    _mm256_andnot_si256(B[y + (x+1)%5], B[y + (x+2)%5]));
            }
        }

        // ι (iota)
        state[0] = _mm256_xor_si256(state[0], _mm256_set1_epi64x(RC[round]));
    }
}

// Hash 4 independent 64-byte inputs, produce 4 × 32-byte outputs
// inputs: 4 pointers to 64-byte buffers
// outputs: 4 pointers to 32-byte buffers
static inline void keccak256_x4(
    const uint8_t* in0, const uint8_t* in1,
    const uint8_t* in2, const uint8_t* in3,
    uint8_t* out0, uint8_t* out1,
    uint8_t* out2, uint8_t* out3)
{
    __m256i state[25];

    // Initialize state to zero
    __m256i zero = _mm256_setzero_si256();
    for (int i = 0; i < 25; i++) state[i] = zero;

    // Absorb: 64 bytes of input = 8 uint64 words
    // Rate for keccak-256: 136 bytes (17 uint64 words), so 64 bytes < rate → single block
    // Load 8 words from each input, interleave into AVX2 lanes
    for (int w = 0; w < 8; w++) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, in0 + w*8, 8);
        memcpy(&w1, in1 + w*8, 8);
        memcpy(&w2, in2 + w*8, 8);
        memcpy(&w3, in3 + w*8, 8);
        state[w] = _mm256_set_epi64x(w3, w2, w1, w0);
    }

    // Padding: Keccak padding for 64-byte message with rate=136
    // Pad byte at position 64: 0x01
    // Last byte of rate block (position 135): 0x80
    // Word 8 (bytes 64-71): byte 0 = 0x01 → word = 0x01
    // Word 16 (bytes 128-135): byte 7 = 0x80 → word = 0x8000000000000000
    state[8] = _mm256_xor_si256(state[8], _mm256_set1_epi64x(0x01));
    state[16] = _mm256_xor_si256(state[16], _mm256_set1_epi64x((int64_t)0x8000000000000000ULL));

    // Permute
    keccak_f1600_x4(state);

    // Squeeze: extract first 32 bytes (4 words) from each hash
    for (int w = 0; w < 4; w++) {
        // Extract individual lanes
        alignas(32) uint64_t lanes[4];
        _mm256_store_si256((__m256i*)lanes, state[w]);
        memcpy(out0 + w*8, &lanes[0], 8);
        memcpy(out1 + w*8, &lanes[1], 8);
        memcpy(out2 + w*8, &lanes[2], 8);
        memcpy(out3 + w*8, &lanes[3], 8);
    }
}

} // namespace keccak_avx2
