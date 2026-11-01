// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: SHA-512 of a 32-byte message on the GPU (FIPS 180-4), for
// ed25519 key derivation (Solana: scalar = clamp(SHA-512(seed)[0..31])).
// Round constants: the cube roots of the first 80 primes, IV: the square roots
// of the first 8 (FIPS 180-4).
// ============================================================================
#pragma once
#include <cstdint>

namespace ed {

static __device__ __constant__ uint64_t SHA512_K[80] = {
    0x428a2f98d728ae22ull, 0x7137449123ef65cdull, 0xb5c0fbcfec4d3b2full, 0xe9b5dba58189dbbcull,
    0x3956c25bf348b538ull, 0x59f111f1b605d019ull, 0x923f82a4af194f9bull, 0xab1c5ed5da6d8118ull,
    0xd807aa98a3030242ull, 0x12835b0145706fbeull, 0x243185be4ee4b28cull, 0x550c7dc3d5ffb4e2ull,
    0x72be5d74f27b896full, 0x80deb1fe3b1696b1ull, 0x9bdc06a725c71235ull, 0xc19bf174cf692694ull,
    0xe49b69c19ef14ad2ull, 0xefbe4786384f25e3ull, 0x0fc19dc68b8cd5b5ull, 0x240ca1cc77ac9c65ull,
    0x2de92c6f592b0275ull, 0x4a7484aa6ea6e483ull, 0x5cb0a9dcbd41fbd4ull, 0x76f988da831153b5ull,
    0x983e5152ee66dfabull, 0xa831c66d2db43210ull, 0xb00327c898fb213full, 0xbf597fc7beef0ee4ull,
    0xc6e00bf33da88fc2ull, 0xd5a79147930aa725ull, 0x06ca6351e003826full, 0x142929670a0e6e70ull,
    0x27b70a8546d22ffcull, 0x2e1b21385c26c926ull, 0x4d2c6dfc5ac42aedull, 0x53380d139d95b3dfull,
    0x650a73548baf63deull, 0x766a0abb3c77b2a8ull, 0x81c2c92e47edaee6ull, 0x92722c851482353bull,
    0xa2bfe8a14cf10364ull, 0xa81a664bbc423001ull, 0xc24b8b70d0f89791ull, 0xc76c51a30654be30ull,
    0xd192e819d6ef5218ull, 0xd69906245565a910ull, 0xf40e35855771202aull, 0x106aa07032bbd1b8ull,
    0x19a4c116b8d2d0c8ull, 0x1e376c085141ab53ull, 0x2748774cdf8eeb99ull, 0x34b0bcb5e19b48a8ull,
    0x391c0cb3c5c95a63ull, 0x4ed8aa4ae3418acbull, 0x5b9cca4f7763e373ull, 0x682e6ff3d6b2b8a3ull,
    0x748f82ee5defb2fcull, 0x78a5636f43172f60ull, 0x84c87814a1f0ab72ull, 0x8cc702081a6439ecull,
    0x90befffa23631e28ull, 0xa4506cebde82bde9ull, 0xbef9a3f7b2c67915ull, 0xc67178f2e372532bull,
    0xca273eceea26619cull, 0xd186b8c721c0c207ull, 0xeada7dd6cde0eb1eull, 0xf57d4f7fee6ed178ull,
    0x06f067aa72176fbaull, 0x0a637dc5a2c898a6ull, 0x113f9804bef90daeull, 0x1b710b35131c471bull,
    0x28db77f523047d84ull, 0x32caab7b40c72493ull, 0x3c9ebe0a15c9bebcull, 0x431d67c49c100d4cull,
    0x4cc5d4becb3e42b6ull, 0x597f299cfc657e2aull, 0x5fcb6fab3ad6faecull, 0x6c44198c4a475817ull,
};

__device__ __forceinline__ uint64_t rotr64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

// out[0..3] = the first 32 bytes of SHA-512(msg) as big-endian 64-bit words
// (the only part ed25519 key derivation needs); msg = 4 big-endian words.
__device__ __forceinline__ void sha512_32_first(const uint64_t msg[4], uint64_t out[4]) {
    uint64_t w[16];
    w[0] = msg[0]; w[1] = msg[1]; w[2] = msg[2]; w[3] = msg[3];
    w[4] = 0x8000000000000000ull;                        // padding bit
    #pragma unroll
    for (int i = 5; i < 15; ++i) w[i] = 0;
    w[15] = 256;                                         // message length in bits
    uint64_t a = 0x6a09e667f3bcc908ull, b = 0xbb67ae8584caa73bull, c = 0x3c6ef372fe94f82bull,
             d = 0xa54ff53a5f1d36f1ull, e = 0x510e527fade682d1ull, f = 0x9b05688c2b3e6c1full,
             g = 0x1f83d9abfb41bd6bull, h = 0x5be0cd19137e2179ull;
    #pragma unroll
    for (int i = 0; i < 80; ++i) {
        if (i >= 16) {
            const uint64_t w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
            w[i & 15] += (rotr64(w15, 1) ^ rotr64(w15, 8) ^ (w15 >> 7)) + w[(i - 7) & 15]
                       + (rotr64(w2, 19) ^ rotr64(w2, 61) ^ (w2 >> 6));
        }
        const uint64_t t1 = h + (rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41)) + ((e & f) ^ (~e & g))
                          + SHA512_K[i] + w[i & 15];
        const uint64_t t2 = (rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    out[0] = a + 0x6a09e667f3bcc908ull; out[1] = b + 0xbb67ae8584caa73bull;
    out[2] = c + 0x3c6ef372fe94f82bull; out[3] = d + 0xa54ff53a5f1d36f1ull;
}

// Word 3 of SHA-512/256(msg) (FIPS 180-4 5.3.6.2: SHA-512 with its own IV,
// truncated): its low 32 bits are the digest's last 4 bytes (Algorand's
// address checksum). msg = 4 big-endian words, as sha512_32_first.
__device__ __forceinline__ uint64_t sha512_256_word3(const uint64_t msg[4]) {
    uint64_t w[16];
    w[0] = msg[0]; w[1] = msg[1]; w[2] = msg[2]; w[3] = msg[3];
    w[4] = 0x8000000000000000ull;
    #pragma unroll
    for (int i = 5; i < 15; ++i) w[i] = 0;
    w[15] = 256;
    uint64_t a = 0x22312194fc2bf72cull, b = 0x9f555fa3c84c64c2ull, c = 0x2393b86b6f53b151ull,
             d = 0x963877195940eabdull, e = 0x96283ee2a88effe3ull, f = 0xbe5e1e2553863992ull,
             g = 0x2b0199fc2c85b8aaull, h = 0x0eb72ddc81c52ca2ull;
    #pragma unroll
    for (int i = 0; i < 80; ++i) {
        if (i >= 16) {
            const uint64_t w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
            w[i & 15] += (rotr64(w15, 1) ^ rotr64(w15, 8) ^ (w15 >> 7)) + w[(i - 7) & 15]
                       + (rotr64(w2, 19) ^ rotr64(w2, 61) ^ (w2 >> 6));
        }
        const uint64_t t1 = h + (rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41)) + ((e & f) ^ (~e & g))
                          + SHA512_K[i] + w[i & 15];
        const uint64_t t2 = (rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    return d + 0x963877195940eabdull;
}

} // namespace ed
