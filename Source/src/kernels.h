// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
#include <cstdint>
#include "types.h"

// Upload derived constants to GPU __constant__ memory.
// Must be called once before any kernel launch.
// Takes 4x64-bit LE limbs for each constant.
void uploadConstants(
    const uint64_t negGx[4],       // p - G_x
    const uint64_t negGy[4],       // p - G_y
    const uint64_t neg2Gy[4],      // p - 2*G_y  (mod p)
    const uint64_t tripleNegGx[4], // 3*(p - G_x) (mod p)
    const uint64_t beta[4],        // GLV beta: phi(P).x = beta * P.x (mod p)
    const uint64_t beta2[4]        // beta^2 (mod p): phi^2(P).x = beta^2 * P.x
);

// Upload precomp table to GPU global memory.
// Returns device pointer (caller must cudaFree).
uint64_t* uploadPrecomp(const uint64_t precomp[][8], size_t count);

// Fused-step tables: build i*G (i = 1..H) and (2H+1)*G into a device scratch
// buffer of (2H + 2) * 4 uint64 limbs, then copy it into __constant__ memory.
void launchBuildTable(const uint64_t* d_precomp, uint64_t* d_table, cudaStream_t stream);
void uploadStepTables(const uint64_t* d_table);

// Kernel launches — all operate on device buffers.
// Init: center per thread = pub + (seed + id*2^192 + H) * G  (needs step tables).
void launchInit(
    const uint64_t* d_precomp,       // precomp table on GPU
    uint64_t* d_centers,             // output: x[4], y[4] per thread
    Result* d_result,                // output: zeroed result buffer
    const Seed& seed,                // random 256-bit seed
    const uint64_t pubX[4],          // base public key X (4x64 LE)
    const uint64_t pubY[4],          // base public key Y (4x64 LE)
    uint32_t count,                  // total thread count
    uint32_t blockSize,              // CUDA block size
    cudaStream_t stream
);

// Fused step: each thread covers `steps` groups of 2H+1 keys, hashing and
// scoring every point. stepBase = steps already done by earlier launches.
// Each coin has its own compiled step kernel; `coin` picks it. BTC has a
// second one that scores with the real Base58Check checksum (btcChecksum:
// patterns fixing any position >= 26, see coin_btc.cuh), and so do LTC/DOGE
// and TRX; ignored for ETH and BC1Q.
void launchStep(
    Coin coin,
    bool btcChecksum,
    uint64_t* d_centers,
    Result* d_result,
    uint32_t count,
    uint32_t steps,
    uint64_t stepBase,
    uint32_t blockSize,
    cudaStream_t stream
);

#ifdef VANITY_DEBUG_HITS
void debugHitsInit(unsigned long long cap);
void debugHitsDump(const char* path, const uint64_t seed[4], unsigned long long totalHashes);
#endif

// Max resident vanity_step blocks per SM for a block size (occupancy API).
int stepBlocksPerSM(Coin coin, bool btcChecksum, uint32_t blockSize);

// Largest vanity_step block size this build can launch (register-limited).
uint32_t stepMaxBlockSize(Coin coin, bool btcChecksum);

// Upload score matching config to __constant__ memory (call once at setup).
//   data1/2  : the Mode's pattern bytes (BTC: 34 chars; ETH: 20 bytes, rest 0).
//   The remaining parameters are BTC-only (ETH passes 0, 255, 0):
//   p1_lo/hi : hash160[0] range for position-1 pre-filter (0,255 = disabled).
//   lastIter : highest div58 iteration index needed (0..32) for the early-exit
//              Base58 scoring helper. For patterns where all fixed chars are
//              at the END of the address, this is small and the helper aborts
//              quickly. For start-patterns, this is 32 (must iterate fully).
void uploadScoreConfig(const uint8_t data1[VANITY_MAX_PATTERN], const uint8_t data2[VANITY_MAX_PATTERN],
                       uint8_t scoreMax, bool enabled,
                       uint8_t p1_lo, uint8_t p1_hi,
                       uint8_t lastIter);

// BTC prefix gate for prefix patterns (see Dispatcher): count inclusive ranges on
// the top 64 bits of hash160, prefixLen = number of fixed chars (positions
// 1..prefixLen); prefixLen 0 disables the gate (non-prefix patterns).
// bc1q / Cosmos patterns that fix checksum chars (vanity_step_bc1q_cs): the
// bech32 polymod state after the prefix, the 6 checksum chars as 30 bits
// (target / mask, first char in bits 29..25), and the number of fixed data chars.
void uploadBech32Checksum(uint32_t init, uint32_t target, uint32_t mask, uint32_t dataFixed);
void uploadPrefixGate(const uint64_t* lo, const uint64_t* hi, uint32_t count, uint8_t prefixLen);
// Nostr npub pattern: x mask / value (little-endian limbs), bech32 checksum init / target / mask, the match score.
void uploadNpubPattern(const uint64_t mask[4], const uint64_t value[4],
                       uint32_t chkInit, uint32_t chkTarget, uint32_t chkMask, uint32_t target);

// Version byte for LTC / DOGE / TRX (Base58Check, coin_b58v.cuh). Stored in
// d_scoreData2[0], so call it AFTER uploadScoreConfig.
void uploadB58Version(uint8_t version);

// Update scoreMax in __constant__ memory (call when a better match is found)
void updateScoreMax(uint8_t scoreMax);
