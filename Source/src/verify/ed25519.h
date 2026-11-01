// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate check module: ed25519 (RFC 8032), the curve of Monero, Solana,
// Stellar, Algorand and MultiversX. Extended coordinates with the complete
// addition formula (it also doubles), plain double-and-add. Slow and simple.
// ============================================================================
#pragma once
#include "bignum.h"
#include "hash.h"

namespace check {
namespace ed {

const U256& P();        // 2^255 - 19
const U256& L();        // group order 2^252 + 27742317777372353535851937790883648493

struct Point { U256 X, Y, Z, T; };       // x = X/Z, y = Y/Z, x*y = T/Z

Point identity();
Point base();                            // B = (x, 4/5), x even
Point add(const Point& a, const Point& b);
Point mul(const U256& k, const Point& p);
void  affine(const Point& p, U256& x, U256& y);

// RFC 8032 encoding: y little-endian, bit 255 = x & 1. decode() throws
// std::invalid_argument for bytes that are not a curve point.
Bytes encode(const Point& p);
Point decode(const Bytes& b32);

// The ed25519 public key of a 32-byte seed (Solana, Stellar, Algorand,
// MultiversX): a = clamp(SHA-512(seed)[0..31]), A = a * B, encoded.
Bytes seedPublicKey(const Bytes& seed32);

// Monero keys from a spend secret s (any 256-bit value, reduced mod l):
// view secret v = keccak256(s, 32 bytes LE) mod l, public keys S = s B, V = v B.
struct MoneroKeys { U256 spend, view; Bytes S, V; };
MoneroKeys moneroKeys(const U256& s);

} // namespace ed
} // namespace check
