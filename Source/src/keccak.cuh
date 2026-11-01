// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: Keccak-f[1600] for the GPU (ETH / Tron addresses in kernels.cu,
// the Monero address checksum in kernels_xmr_end.cu).
// ============================================================================
#pragma once
#include <cstdint>

// High-performance Keccak-f[1600] — fully unrolled, no constant memory lookups
// Replaces UltrafastSecp256k1's generic keccak256.cuh for the iterate hot path
namespace secp256k1_gpu {

__device__ __forceinline__ uint64_t rotl64(uint64_t x, int n) {
    return (x << (n & 63)) | (x >> ((64 - n) & 63));
}

__device__ __forceinline__ void keccak_f1600(uint64_t s[25]) {
    // Round constants hardcoded — no __constant__ memory lookup
    static constexpr uint64_t RC[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL,
        0x800000000000808AULL, 0x8000000080008000ULL,
        0x000000000000808BULL, 0x0000000080000001ULL,
        0x8000000080008081ULL, 0x8000000000008009ULL,
        0x000000000000008AULL, 0x0000000000000088ULL,
        0x0000000080008009ULL, 0x000000008000000AULL,
        0x000000008000808BULL, 0x800000000000008BULL,
        0x8000000000008089ULL, 0x8000000000008003ULL,
        0x8000000000008002ULL, 0x8000000000000080ULL,
        0x000000000000800AULL, 0x800000008000000AULL,
        0x8000000080008081ULL, 0x8000000000008080ULL,
        0x0000000080000001ULL, 0x8000000080008008ULL,
    };

    #pragma unroll
    for (int round = 0; round < 24; ++round) {
        // theta
        uint64_t C0 = s[0]^s[5]^s[10]^s[15]^s[20];
        uint64_t C1 = s[1]^s[6]^s[11]^s[16]^s[21];
        uint64_t C2 = s[2]^s[7]^s[12]^s[17]^s[22];
        uint64_t C3 = s[3]^s[8]^s[13]^s[18]^s[23];
        uint64_t C4 = s[4]^s[9]^s[14]^s[19]^s[24];

        uint64_t D0 = C4 ^ rotl64(C1, 1);
        uint64_t D1 = C0 ^ rotl64(C2, 1);
        uint64_t D2 = C1 ^ rotl64(C3, 1);
        uint64_t D3 = C2 ^ rotl64(C4, 1);
        uint64_t D4 = C3 ^ rotl64(C0, 1);

        s[0]^=D0; s[5]^=D0; s[10]^=D0; s[15]^=D0; s[20]^=D0;
        s[1]^=D1; s[6]^=D1; s[11]^=D1; s[16]^=D1; s[21]^=D1;
        s[2]^=D2; s[7]^=D2; s[12]^=D2; s[17]^=D2; s[22]^=D2;
        s[3]^=D3; s[8]^=D3; s[13]^=D3; s[18]^=D3; s[23]^=D3;
        s[4]^=D4; s[9]^=D4; s[14]^=D4; s[19]^=D4; s[24]^=D4;

        // rho + pi (fully unrolled, compile-time rotation offsets)
        // pi: B[y][2x+3y] = rot(s[x][y], offset[x][y])
        // Using linear index: B[j + 5*((2*i + 3*j) % 5)] = rotl(s[i + 5*j], off)
        uint64_t t0  = s[0];  // rot 0
        uint64_t t1  = rotl64(s[1],  1);
        uint64_t t2  = rotl64(s[2],  62);
        uint64_t t3  = rotl64(s[3],  28);
        uint64_t t4  = rotl64(s[4],  27);
        uint64_t t5  = rotl64(s[5],  36);
        uint64_t t6  = rotl64(s[6],  44);
        uint64_t t7  = rotl64(s[7],  6);
        uint64_t t8  = rotl64(s[8],  55);
        uint64_t t9  = rotl64(s[9],  20);
        uint64_t t10 = rotl64(s[10], 3);
        uint64_t t11 = rotl64(s[11], 10);
        uint64_t t12 = rotl64(s[12], 43);
        uint64_t t13 = rotl64(s[13], 25);
        uint64_t t14 = rotl64(s[14], 39);
        uint64_t t15 = rotl64(s[15], 41);
        uint64_t t16 = rotl64(s[16], 45);
        uint64_t t17 = rotl64(s[17], 15);
        uint64_t t18 = rotl64(s[18], 21);
        uint64_t t19 = rotl64(s[19], 8);
        uint64_t t20 = rotl64(s[20], 18);
        uint64_t t21 = rotl64(s[21], 2);
        uint64_t t22 = rotl64(s[22], 61);
        uint64_t t23 = rotl64(s[23], 56);
        uint64_t t24 = rotl64(s[24], 14);

        // pi permutation: B[pi(i)] = t[i]
        // pi maps (x,y) -> (y, 2x+3y mod 5)
        // s[0]=B[0], s[1]=B[10], s[2]=B[20], s[3]=B[5], s[4]=B[15]
        // etc. Precomputed destination indices:
        // src -> dst: 0->0, 1->10, 2->20, 3->5, 4->15,
        //             5->16, 6->1, 7->11, 8->21, 9->6,
        //             10->7, 11->17, 12->2, 13->12, 14->22,
        //             15->23, 16->8, 17->18, 18->3, 19->13,
        //             20->14, 21->24, 22->9, 23->19, 24->4
        uint64_t B0=t0, B1=t6, B2=t12, B3=t18, B4=t24;
        uint64_t B5=t3, B6=t9, B7=t10, B8=t16, B9=t22;
        uint64_t B10=t1, B11=t7, B12=t13, B13=t19, B14=t20;
        uint64_t B15=t4, B16=t5, B17=t11, B18=t17, B19=t23;
        uint64_t B20=t2, B21=t8, B22=t14, B23=t15, B24=t21;

        // chi
        s[0]  = B0  ^ ((~B1)  & B2);
        s[1]  = B1  ^ ((~B2)  & B3);
        s[2]  = B2  ^ ((~B3)  & B4);
        s[3]  = B3  ^ ((~B4)  & B0);
        s[4]  = B4  ^ ((~B0)  & B1);
        s[5]  = B5  ^ ((~B6)  & B7);
        s[6]  = B6  ^ ((~B7)  & B8);
        s[7]  = B7  ^ ((~B8)  & B9);
        s[8]  = B8  ^ ((~B9)  & B5);
        s[9]  = B9  ^ ((~B5)  & B6);
        s[10] = B10 ^ ((~B11) & B12);
        s[11] = B11 ^ ((~B12) & B13);
        s[12] = B12 ^ ((~B13) & B14);
        s[13] = B13 ^ ((~B14) & B10);
        s[14] = B14 ^ ((~B10) & B11);
        s[15] = B15 ^ ((~B16) & B17);
        s[16] = B16 ^ ((~B17) & B18);
        s[17] = B17 ^ ((~B18) & B19);
        s[18] = B18 ^ ((~B19) & B15);
        s[19] = B19 ^ ((~B15) & B16);
        s[20] = B20 ^ ((~B21) & B22);
        s[21] = B21 ^ ((~B22) & B23);
        s[22] = B22 ^ ((~B23) & B24);
        s[23] = B23 ^ ((~B24) & B20);
        s[24] = B24 ^ ((~B20) & B21);

        // iota
        s[0] ^= RC[round];
    }
}

} // namespace secp256k1_gpu
