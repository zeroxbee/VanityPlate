// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
// ed25519 kernels (kernels_ed.cu): Monero primary-address prefix search.
#include <cstdint>
#include <cuda_runtime.h>
#include "types.h"

// Build the i*B and (2H+1)*B tables (once, before edLaunchInit).
void edBuildTables();

// Copy the tables into a device buffer of (3H + 3) * 32 bytes (kernels_xmr_end.cu).
void edCopyTables(void* d_out);

// Centers: pub + (seed + id * 2^192 + H) * B, affine x[4], y[4] per thread.
// pub = (pubX, pubY) is the affine public point the search starts from (-z).
void edLaunchInit(uint64_t* d_centers, const uint64_t seed[4], const uint64_t pubX[4], const uint64_t pubY[4],
                  uint32_t count, uint32_t blockSize, cudaStream_t stream);

// One launch of the Monero step kernel: `steps` groups of 2H+1 keys per thread.
void edLaunchStep(uint64_t* d_centers, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                  uint32_t blockSize, cudaStream_t stream);

int edStepBlocksPerSM(uint32_t blockSize);
uint32_t edStepMaxBlockSize();

// Pattern chars 0..10 (data1 = char or 0, data2 = other case or 0), and the
// prefix gate: inclusive ranges of the 8-byte block value (0x12 || S[0..6]).
void xmrUploadScore(const uint8_t data1[11], const uint8_t data2[11], uint8_t scoreMax, bool enabled,
                    const uint64_t* gateLo, const uint64_t* gateHi, uint32_t gateCount, uint8_t prefixLen);
void xmrUpdateScoreMax(uint8_t scoreMax);

#ifdef VANITY_DEBUG_HITS
void edDebugHitsInit(unsigned long long cap);
void edDebugHitsDump(const char* path, const uint64_t seed[4], unsigned long long totalHashes);
#endif
