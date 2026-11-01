// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// VanityPlate check module: ed25519 (see ed25519.h).
#include "ed25519.h"
#include <stdexcept>

namespace check {
namespace ed {

const U256& P() {
    static const U256 v = U256::fromHex("7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFED");
    return v;
}
const U256& L() {
    static const U256 v = U256::fromHex("1000000000000000000000000000000014DEF9DEA2F79CD65812631A5CF5D3ED");
    return v;
}
static const U256& D() {                 // d = -121665 / 121666
    static const U256 v = U256::fromHex("52036CEE2B6FFE738CC740797779E89800700A4D4141D8AB75EB4DCA135978A3");
    return v;
}

Point identity() {
    Point r;
    r.Y = U256::fromU64(1);
    r.Z = U256::fromU64(1);
    return r;
}

Point base() {
    Point b;
    b.X = U256::fromHex("216936D3CD6E53FEC0A4E231FDD6DC5C692CC7609525A7B2C9562D608F25D51A");
    b.Y = U256::fromHex("6666666666666666666666666666666666666666666666666666666666666658");
    b.Z = U256::fromU64(1);
    b.T = mulmod(b.X, b.Y, P());
    return b;
}

// add-2008-hwcd-3 for a = -1: complete on ed25519, so it doubles as well.
Point add(const Point& a, const Point& b) {
    const U256& p = P();
    const U256 A = mulmod(submod(a.Y, a.X, p), submod(b.Y, b.X, p), p);
    const U256 B = mulmod(addmod(a.Y, a.X, p), addmod(b.Y, b.X, p), p);
    const U256 C = mulmod(mulmod(a.T, addmod(D(), D(), p), p), b.T, p);
    const U256 Dz = mulmod(addmod(a.Z, a.Z, p), b.Z, p);
    const U256 E = submod(B, A, p), F = submod(Dz, C, p), G = addmod(Dz, C, p), H = addmod(B, A, p);
    Point r;
    r.X = mulmod(E, F, p);
    r.Y = mulmod(G, H, p);
    r.Z = mulmod(F, G, p);
    r.T = mulmod(E, H, p);
    return r;
}

Point mul(const U256& k, const Point& pt) {
    Point result = identity(), addend = pt;
    for (int i = 0; i < 256; ++i) {
        if (k.bit(i)) result = add(result, addend);
        addend = add(addend, addend);
    }
    return result;
}

void affine(const Point& pt, U256& x, U256& y) {
    const U256 zi = invmod(pt.Z, P());
    x = mulmod(pt.X, zi, P());
    y = mulmod(pt.Y, zi, P());
}

Bytes encode(const Point& pt) {
    U256 x, y;
    affine(pt, x, y);
    Bytes out(32);
    y.toBytesLE(out.data());
    if (x.isOdd()) out[31] |= 0x80;
    return out;
}

Point decode(const Bytes& b) {
    if (b.size() != 32) throw std::invalid_argument("an ed25519 point is 32 bytes");
    Bytes yb = b;
    const bool sign = (yb[31] & 0x80) != 0;
    yb[31] &= 0x7F;
    const U256& p = P();
    const U256 y = U256::fromBytesLE(yb.data());
    if (cmp(y, p) >= 0) throw std::invalid_argument("not a valid ed25519 point (y >= p)");
    // x^2 = (y^2 - 1) / (d y^2 + 1); candidate x = (u/v)^((p+3)/8) (RFC 8032 5.1.3)
    const U256 one = U256::fromU64(1), y2 = mulmod(y, y, p);
    const U256 u = submod(y2, one, p), v = addmod(mulmod(D(), y2, p), one, p);
    const U256 uv = mulmod(u, invmod(v, p), p);
    U256 e;                                                         // (p + 3) / 8
    add(e, p, U256::fromU64(3));
    for (int k = 0; k < 7; ++k) e.w[k] = (e.w[k] >> 3) | (e.w[k + 1] << 29);
    e.w[7] >>= 3;
    U256 x = powmod(uv, e, p);
    if (mulmod(x, x, p) != uv) {
        // times sqrt(-1) = 2^((p-1)/4)
        U256 e2;
        sub(e2, p, one);
        for (int k = 0; k < 7; ++k) e2.w[k] = (e2.w[k] >> 2) | (e2.w[k + 1] << 30);
        e2.w[7] >>= 2;
        x = mulmod(x, powmod(U256::fromU64(2), e2, p), p);
        if (mulmod(x, x, p) != uv) throw std::invalid_argument("not a valid ed25519 point");
    }
    if (x.isZero() && sign) throw std::invalid_argument("not a valid ed25519 point (x = 0 with sign bit)");
    if (x.isOdd() != sign) x = submod(U256(), x, p);
    Point pt;
    pt.X = x; pt.Y = y; pt.Z = one; pt.T = mulmod(x, y, p);
    return pt;
}

Bytes seedPublicKey(const Bytes& seed32) {
    Bytes h = sha512(seed32);
    h.resize(32);
    h[0] &= 248; h[31] &= 127; h[31] |= 64;                          // clamp
    const U256 a = U256::fromBytesLE(h.data());
    return encode(mul(a, base()));
}

MoneroKeys moneroKeys(const U256& s) {
    MoneroKeys k;
    k.spend = modm(s, L());
    uint8_t sb[32];
    k.spend.toBytesLE(sb);
    const Bytes hv = keccak256(sb, 32);
    k.view = modm(U256::fromBytesLE(hv.data()), L());
    k.S = encode(mul(k.spend, base()));
    k.V = encode(mul(k.view, base()));
    return k;
}

} // namespace ed
} // namespace check
