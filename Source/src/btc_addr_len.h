// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
#include <cstdint>

// Is the P2PKH address of this hash160 34 characters long?
//
// Address = '1' per leading zero byte of 0x00 || hash160 || checksum, then the
// Base58 digits of V = hash160 || checksum without leading zeros. The fast
// scoring (GPU and CPU) always produces '1' + 33 digits, which equals the real
// address only when it's 34 chars. ~4% of addresses are shorter (V < 58^32 for
// a hash with no leading zero byte); there, the fast encoding would carry an
// extra '1' and every pattern position would be off by one. A 34-char pattern
// can't match them, so callers simply never record them.
//
// With z = leading zero bytes of hash160, the address is 34 chars iff
// V >= 58^(32-z). Compared on the top 64 bits of hash160 against
// ceil(58^(32-z) / 2^32) (the checksum can't move the result except on an
// exact 64-bit tie, ~2^-64). Only called on the rare path, before recording a
// new best score.

#ifdef __CUDACC__
#define BTC_HD __host__ __device__ __forceinline__
#else
#define BTC_HD inline
#endif

BTC_HD bool btc_address_is_34(const uint8_t h[20]) {
    uint64_t top = 0;
    for (int i = 0; i < 8; ++i) top = (top << 8) | h[i];
    if (top >= 0x0AF820335D9B3D9Cull) return true;     // z = 0, ~96% of hashes
    if (top >> 56) return false;                       // z = 0 and short
    // Hash starts with a zero byte (1 in 256). z >= 3 is always short
    // (V < 2^168 < 58^29), so only z = 1 and 2 need a compare.
    if (top >> 48) return top >= 0x00306A7C78C94C18ull; // z = 1: 58^31
    if (top >> 40) return top >= 0x0000D5B2B2A25E00ull; // z = 2: 58^30
    return false;
}
