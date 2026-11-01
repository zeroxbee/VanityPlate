// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate check module: secp256k1 (SEC 2), affine coordinates with one
// modular inversion per addition: the textbook formulas, slow and plain.
// ============================================================================
#pragma once
#include "bignum.h"
#include "hash.h"

namespace check {
namespace secp {

const U256& P();        // field prime 2^256 - 2^32 - 977
const U256& N();        // group order
const U256& LAMBDA();   // GLV: lambda * (x, y) = (beta * x, y), lambda^3 = 1 (mod n)

struct Point {
    U256 x, y;
    bool inf = true;    // the point at infinity
};

Point G();
Point add(const Point& a, const Point& b);
Point mul(const U256& k, const Point& p);                      // k * p, double-and-add
Point pubkey(const U256& priv);                                // priv * G
bool  onCurve(const Point& p);

Bytes compressed(const Point& p);                              // 02/03 || x  (33 bytes)
Bytes uncompressedXY(const Point& p);                          // x || y (64 bytes, no 04 prefix)

// Parse a public key: 128 hex (x || y), 130 hex (04 || x || y) or 66 hex
// (02/03 || x). Throws std::invalid_argument when it isn't on the curve.
Point parsePubkey(const std::string& hex);

// The private key of a GPU result: k = seed + offset (mod n), then the GLV /
// negation variant the kernel reports: k * lambda^(v mod 3), negated for v >= 3.
U256 combine(const U256& seed, const U256& offset, int variant);

// The same without the secret (bring-your-own-public-key mode): the public
// point of that key, (pub + offset * G) with the variant applied:
// phi(x, y) = (beta * x, y) per lambda step, (x, -y) for v >= 3.
Point combinePublic(const Point& pub, const U256& offset, int variant);

} // namespace secp
} // namespace check
