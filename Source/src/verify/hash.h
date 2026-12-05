// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate check module: hash functions, written from their specifications
// (FIPS 180-4 SHA-256 / SHA-512 / SHA-512/256, RIPEMD-160 by Dobbertin, Bosselaers
// and Preneel, Keccak-256 as used by Ethereum and Monero = Keccak with 0x01
// padding, and FIPS 202 SHA3-256 for Tor = the same with 0x06 padding). Plain
// loops, no tables beyond the constants.
// ============================================================================
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace check {

using Bytes = std::vector<uint8_t>;

Bytes sha256(const uint8_t* data, size_t len);
Bytes ripemd160(const uint8_t* data, size_t len);
Bytes keccak256(const uint8_t* data, size_t len);
Bytes sha3_256(const uint8_t* data, size_t len);              // FIPS 202 (Tor onion checksum)
Bytes sha512(const uint8_t* data, size_t len);
Bytes sha512_256(const uint8_t* data, size_t len);            // SHA-512/256 (its own IV, 32 bytes)

inline Bytes sha512(const Bytes& b)     { return sha512(b.data(), b.size()); }
inline Bytes sha512_256(const Bytes& b) { return sha512_256(b.data(), b.size()); }
inline Bytes sha256(const Bytes& b)    { return sha256(b.data(), b.size()); }
inline Bytes ripemd160(const Bytes& b) { return ripemd160(b.data(), b.size()); }
inline Bytes keccak256(const Bytes& b) { return keccak256(b.data(), b.size()); }
inline Bytes sha3_256(const Bytes& b)  { return sha3_256(b.data(), b.size()); }
inline Bytes hash160(const Bytes& b)   { return ripemd160(sha256(b)); }      // Bitcoin's HASH160
inline Bytes sha256d(const Bytes& b)   { return sha256(sha256(b)); }         // Bitcoin's double SHA-256

} // namespace check
