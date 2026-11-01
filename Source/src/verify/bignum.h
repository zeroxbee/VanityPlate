// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate check module: 256-bit unsigned integers and arithmetic modulo an
// odd modulus. Written for clarity, not speed (a found key is checked in
// milliseconds). Shares no code with the GPU kernels or the CPU worker.
// ============================================================================
#pragma once
#include <cstdint>
#include <string>

namespace check {

// 256-bit unsigned integer, 8 x 32-bit words, w[0] = least significant.
struct U256 {
    uint32_t w[8] = {};
    static U256 fromHex(const std::string& hex);              // up to 64 hex digits, big-endian
    static U256 fromBytesBE(const uint8_t b[32]);
    static U256 fromBytesLE(const uint8_t b[32]);
    static U256 fromU64(uint64_t v);
    void toBytesBE(uint8_t out[32]) const;
    void toBytesLE(uint8_t out[32]) const;
    std::string hex() const;                                   // 64 lowercase hex digits
    bool isZero() const;
    bool isOdd() const { return w[0] & 1; }
    bool bit(int i) const { return (w[i >> 5] >> (i & 31)) & 1; }
};

int  cmp(const U256& a, const U256& b);                        // -1, 0, 1
bool operator==(const U256& a, const U256& b);
inline bool operator!=(const U256& a, const U256& b) { return !(a == b); }

// Plain 256-bit arithmetic; the return value is the carry / borrow out.
uint32_t add(U256& r, const U256& a, const U256& b);
uint32_t sub(U256& r, const U256& a, const U256& b);

// Remainder of a little-endian number of n 32-bit words modulo m (m > 0).
U256 remWords(const uint32_t* x, int n, const U256& m);

// Arithmetic modulo m (m odd, > 2). Inputs may be any 256-bit values.
U256 modm(const U256& a, const U256& m);
U256 addmod(const U256& a, const U256& b, const U256& m);
U256 submod(const U256& a, const U256& b, const U256& m);
U256 mulmod(const U256& a, const U256& b, const U256& m);
U256 powmod(const U256& a, const U256& e, const U256& m);
U256 invmod(const U256& a, const U256& m);                     // a != 0 (mod m), m prime or gcd = 1

} // namespace check
