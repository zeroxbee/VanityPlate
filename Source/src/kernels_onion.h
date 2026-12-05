// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
// Tor v3 onion address prefix search (kernels_onion.cu).
#include <cstdint>
#include <cuda_runtime.h>
#include "types.h"

// Build the i*8B and (2H+1)*8B tables (once, before onionLaunchInit).
void onionBuildTables();

// Centers: pub + 8 * (seed + id * 2^192 + H) * B, affine x[4], y[4] per thread.
// pub = (pubX, pubY) is the public key a0*B; a found offset k means the secret
// scalar a0 + 8k (seed[3] must be 0: the scalar has to stay below 2^255).
void onionLaunchInit(uint64_t* d_centers, const uint64_t seed[4], const uint64_t pubX[4], const uint64_t pubY[4],
                     uint32_t count, uint32_t blockSize, cudaStream_t stream);

// One launch: `steps` groups of 2H+1 keys per thread.
void onionLaunchStep(uint64_t* d_centers, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                     uint32_t blockSize, cudaStream_t stream);

int onionStepBlocksPerSM(uint32_t blockSize);
uint32_t onionStepMaxBlockSize();

// The pattern: up to ONION_MAX_CHARS prefix chars, fixed[i] = 1 and value[i] = the
// char's 5-bit base32 value. Exact matches are reported in result slot `target`
// (the number of fixed chars); enabled = false only measures speed.
constexpr int ONION_MAX_CHARS = 34;
void onionUploadPattern(const uint8_t fixed[ONION_MAX_CHARS], const uint8_t value[ONION_MAX_CHARS],
                        uint8_t target, bool enabled);
