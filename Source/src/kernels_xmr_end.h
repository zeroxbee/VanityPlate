// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
// Monero end patterns, stage 2 (kernels_xmr_end.cu): search the view key V for
// the address end, with the spend key S fixed. Centers: edLaunchInit (as stage 1).
#include <cstdint>
#include <cuda_runtime.h>
#include "types.h"

// The i*B tables, copied from kernels_ed.cu's (edBuildTables first).
void xmrEndBuildTables();
// S = the 32-byte public spend key (as encoded in the address).
void xmrEndUploadSpend(const uint8_t S[32]);
// Address chars 77..94 as Base58 digits (0xFF = any / no other case);
// target = the number of fixed chars (the score of an exact match).
void xmrEndUploadPattern(const uint8_t w1[18], const uint8_t w2[18], uint8_t target, bool enabled);
void xmrEndLaunchStep(uint64_t* d_centers, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                      uint32_t blockSize, cudaStream_t stream);
int xmrEndBlocksPerSM(uint32_t blockSize);
uint32_t xmrEndMaxBlockSize();
