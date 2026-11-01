// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
#include <cstdint>

// 8160 precomputed affine points for init kernel.
// Layout: g_precomp[i] = { x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3] }
// where each element is a 64-bit limb (little-endian: [0] = low).
// Table covers 4 seed limbs x 8 bytes/limb x 255 multiples.
extern const uint64_t g_precomp[8160][8];
