// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
// ============================================================================
// 8-way parallel Keccak-256 using AVX-512F
//
// Same layout as keccak_avx2.hpp, but each __m512i holds 8 corresponding
// 64-bit state words from 8 hashes. AVX-512F gives us two things AVX2 lacks:
//   - vprolq:    native 64-bit rotate (AVX2 needs shift + shift + or)
//   - vpternlogq: any 3-input boolean op in one instruction
//       0x96 = a ^ b ^ c        (theta column parity)
//       0xD2 = a ^ (~b & c)     (chi)
//
// The caller must check for AVX-512F support at runtime before calling.
// MSVC allows AVX-512 intrinsics without /arch:AVX512; GCC/Clang need the
// target attribute below.
// ============================================================================

#include <cstdint>
#include <cstring>
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define KECCAK_AVX512_TARGET __attribute__((target("avx512f")))
#else
#define KECCAK_AVX512_TARGET
#endif

namespace keccak_avx512 {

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

#define XOR3(a, b, c)  _mm512_ternarylogic_epi64((a), (b), (c), 0x96)
#define CHI(a, b, c)   _mm512_ternarylogic_epi64((a), (b), (c), 0xD2)
#define ROL(x, n)      _mm512_rol_epi64((x), (n))

// Keccak-f[1600] on 8 parallel states.
// Rotation amounts must be immediates for vprolq, so rho+pi is unrolled by
// hand: B[PI[i]] = rotl(A[i] ^ D[i % 5], ROT[i]) (tables in keccak_avx2.hpp).
KECCAK_AVX512_TARGET
static inline void keccak_f1600_x8(__m512i A[25]) {
    for (int round = 0; round < 24; round++) {
        // θ (theta)
        __m512i C[5], D[5];
        for (int x = 0; x < 5; x++)
            C[x] = XOR3(XOR3(A[x], A[x+5], A[x+10]), A[x+15], A[x+20]);
        for (int x = 0; x < 5; x++)
            D[x] = _mm512_xor_si512(C[(x+4)%5], ROL(C[(x+1)%5], 1));

        // θ application fused into ρ (rho) + π (pi)
        __m512i B[25];
        B[ 0] =     _mm512_xor_si512(A[ 0], D[0]);
        B[10] = ROL(_mm512_xor_si512(A[ 1], D[1]),  1);
        B[20] = ROL(_mm512_xor_si512(A[ 2], D[2]), 62);
        B[ 5] = ROL(_mm512_xor_si512(A[ 3], D[3]), 28);
        B[15] = ROL(_mm512_xor_si512(A[ 4], D[4]), 27);
        B[16] = ROL(_mm512_xor_si512(A[ 5], D[0]), 36);
        B[ 1] = ROL(_mm512_xor_si512(A[ 6], D[1]), 44);
        B[11] = ROL(_mm512_xor_si512(A[ 7], D[2]),  6);
        B[21] = ROL(_mm512_xor_si512(A[ 8], D[3]), 55);
        B[ 6] = ROL(_mm512_xor_si512(A[ 9], D[4]), 20);
        B[ 7] = ROL(_mm512_xor_si512(A[10], D[0]),  3);
        B[17] = ROL(_mm512_xor_si512(A[11], D[1]), 10);
        B[ 2] = ROL(_mm512_xor_si512(A[12], D[2]), 43);
        B[12] = ROL(_mm512_xor_si512(A[13], D[3]), 25);
        B[22] = ROL(_mm512_xor_si512(A[14], D[4]), 39);
        B[23] = ROL(_mm512_xor_si512(A[15], D[0]), 41);
        B[ 8] = ROL(_mm512_xor_si512(A[16], D[1]), 45);
        B[18] = ROL(_mm512_xor_si512(A[17], D[2]), 15);
        B[ 3] = ROL(_mm512_xor_si512(A[18], D[3]), 21);
        B[13] = ROL(_mm512_xor_si512(A[19], D[4]),  8);
        B[14] = ROL(_mm512_xor_si512(A[20], D[0]), 18);
        B[24] = ROL(_mm512_xor_si512(A[21], D[1]),  2);
        B[ 9] = ROL(_mm512_xor_si512(A[22], D[2]), 61);
        B[19] = ROL(_mm512_xor_si512(A[23], D[3]), 56);
        B[ 4] = ROL(_mm512_xor_si512(A[24], D[4]), 14);

        // χ (chi)
        for (int y = 0; y < 25; y += 5) {
            A[y+0] = CHI(B[y+0], B[y+1], B[y+2]);
            A[y+1] = CHI(B[y+1], B[y+2], B[y+3]);
            A[y+2] = CHI(B[y+2], B[y+3], B[y+4]);
            A[y+3] = CHI(B[y+3], B[y+4], B[y+0]);
            A[y+4] = CHI(B[y+4], B[y+0], B[y+1]);
        }

        // ι (iota)
        A[0] = _mm512_xor_si512(A[0], _mm512_set1_epi64((int64_t)RC[round]));
    }
}

#undef XOR3
#undef CHI
#undef ROL

// Hash 8 consecutive 64-byte uncompressed pubkeys (x || y, no 0x04 prefix)
// and write the 8 resulting 20-byte ETH addresses (last 20 bytes of each
// Keccak-256 digest) consecutively to addrs.
//   pubkeys: 8 × 64 bytes, contiguous
//   addrs:   8 × 20 bytes, contiguous
KECCAK_AVX512_TARGET
static inline void eth_address_x8(const uint8_t* pubkeys, uint8_t* addrs) {
    __m512i A[25];

    // Absorb: word w of message j lives at pubkeys + j*64 + w*8.
    // Gather 8 messages' word w into one register (byte offsets, scale 1).
    const __m512i idx = _mm512_set_epi64(448, 384, 320, 256, 192, 128, 64, 0);
    for (int w = 0; w < 8; w++)
        A[w] = _mm512_i64gather_epi64(idx, (const void*)(pubkeys + w * 8), 1);

    // Padding for a 64-byte message with rate 136: 0x01 at byte 64 (word 8),
    // 0x80 at byte 135 (top byte of word 16). Remaining words are zero.
    A[8] = _mm512_set1_epi64(0x01);
    for (int w = 9; w < 25; w++) A[w] = _mm512_setzero_si512();
    A[16] = _mm512_set1_epi64((int64_t)0x8000000000000000ULL);

    keccak_f1600_x8(A);

    // Squeeze: address = digest bytes 12..31 = upper half of word 1, words 2, 3.
    alignas(64) uint64_t w1[8], w2[8], w3[8];
    _mm512_store_si512((void*)w1, A[1]);
    _mm512_store_si512((void*)w2, A[2]);
    _mm512_store_si512((void*)w3, A[3]);
    for (int j = 0; j < 8; j++) {
        uint8_t* out = addrs + j * 20;
        std::memcpy(out,      reinterpret_cast<const uint8_t*>(&w1[j]) + 4, 4);
        std::memcpy(out + 4,  &w2[j], 8);
        std::memcpy(out + 12, &w3[j], 8);
    }
}

} // namespace keccak_avx512
