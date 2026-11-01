// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate frontend: secrets from the operating system's cryptographic
// random generator (Windows: BCryptGenRandom; Linux: getrandom). Never a
// userland PRNG.
// ============================================================================
#pragma once
#include <cstddef>
#include <cstdint>

// Fill buf with n cryptographically secure random bytes; throws std::runtime_error
// if the system generator fails (we never fall back to anything weaker).
void secureRandom(uint8_t* buf, size_t n);

// Overwrite memory that held a secret (not optimized away).
void wipe(void* p, size_t n);
