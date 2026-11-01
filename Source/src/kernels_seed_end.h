// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
// ed25519 end-pattern kernels (kernels_seed_end.cu): seed-coin patterns that fix
// characters past the prefix window. Same launch scheme and fixed-base table
// as kernels_sol.cu (built by solBuildTables); bits = Stellar / Algorand /
// MultiversX, else Solana.
#include <cstdint>
#include <cuda_runtime.h>
#include "types.h"

void endLaunchStep(bool bits, Result* d_result, uint32_t count, uint32_t steps, uint64_t stepBase,
                   const uint64_t master[4], uint32_t blockSize, cudaStream_t stream);
int endStepBlocksPerSM(bool bits, uint32_t blockSize);
uint32_t endStepMaxBlockSize(bool bits);

// Solana: prefix chars 0..19 (data1 = char or 0, data2 = other case) with their
// gate (as solUploadScore), and the suffix: the last sfxLen (<= 10) chars, left
// to right. prefixFixed = fixed chars in the prefix (0: only the suffix counts).
void endUploadSol(const uint8_t data1[20], const uint8_t data2[20], const uint8_t sfx1[10], const uint8_t sfx2[10],
                  uint32_t sfxLen, uint32_t prefixFixed, const uint64_t* gateLo, const uint64_t* gateHi,
                  uint32_t gateCount, uint8_t scoreMax, bool enabled);

// Bit coins: target / mask / char-end markers over the address bit stream in
// key coordinates (words 0..3 = key bits 0..255, word 4 = what follows the key),
// base = fixed chars inside Stellar's version byte, kind 0 XLM / 1 ALGO / 2 EGLD,
// tail0 = the CRC (XLM) or bech32 polymod (EGLD) state before the key.
void endUploadBits(const uint64_t target[5], const uint64_t mask[5], const uint64_t ends[5], uint32_t base,
                   uint32_t kind, uint32_t tail0, uint8_t scoreMax, bool enabled);

void endUpdateScoreMax(uint8_t scoreMax);
