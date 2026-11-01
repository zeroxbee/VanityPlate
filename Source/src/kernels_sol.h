// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
// ed25519 kernels (kernels_sol.cu): Solana address prefix search, and the
// bit-aligned seed coins (Stellar, Algorand, MultiversX): bits = true.
#include <cstdint>
#include <cuda_runtime.h>
#include "types.h"

// Fixed-base table for the seed -> public key derivation (once, at startup).
// Window width W (bits) picked for this GPU's L2, and the table's size.
void solBuildTables();
const void* solTableDevice();       // that table (niels*), for kernels_seed_end.cu
int solWindowBits();
size_t solTableBytes();

// One launch: `steps` x VANITY_SOL_BATCH candidate seeds per thread. master =
// the 32-byte master secret as 4 big-endian words; candidate seed = master with
// its last word plus idx (idx = thread id * 2^40 + counter, see kernels_sol.cu).
void solLaunchStep(bool bits, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                   const uint64_t master[4], uint32_t blockSize, cudaStream_t stream);

int solStepBlocksPerSM(bool bits, uint32_t blockSize);
uint32_t solStepMaxBlockSize(bool bits);

// Pattern chars 0..19 (data1 = char or 0, data2 = other case or 0) and the
// prefix gate: inclusive ranges of the public key's first 8 bytes (big-endian).
void solUploadScore(const uint8_t data1[20], const uint8_t data2[20], uint8_t scoreMax, bool enabled,
                    const uint64_t* gateLo, const uint64_t* gateHi, uint32_t gateCount);
void solUpdateScoreMax(uint8_t scoreMax);

// Bit-aligned coins: target / mask over public key bits 0..127 (word 0 = bytes
// 0..7 big-endian), ends = a 1 at the last bit of every fixed pattern char,
// base = fixed chars inside a version byte (always matched).
void bitsUploadScore(const uint64_t target[2], const uint64_t mask[2], const uint64_t ends[2], uint32_t base,
                     uint8_t scoreMax, bool enabled);
