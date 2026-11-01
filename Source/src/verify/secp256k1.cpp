// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// VanityPlate check module: secp256k1 (see secp256k1.h).
#include "secp256k1.h"
#include <stdexcept>

namespace check {
namespace secp {

const U256& P() {
    static const U256 v = U256::fromHex("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F");
    return v;
}
const U256& N() {
    static const U256 v = U256::fromHex("FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141");
    return v;
}
const U256& LAMBDA() {
    static const U256 v = U256::fromHex("5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72");
    return v;
}

Point G() {
    Point g;
    g.x = U256::fromHex("79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798");
    g.y = U256::fromHex("483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8");
    g.inf = false;
    return g;
}

Point add(const Point& a, const Point& b) {
    if (a.inf) return b;
    if (b.inf) return a;
    const U256& p = P();
    U256 lambda;
    if (a.x == b.x) {
        if (a.y != b.y || a.y.isZero()) return Point{};       // a = -b: the sum is infinity
        // doubling: lambda = 3 x^2 / (2 y)
        const U256 x2 = mulmod(a.x, a.x, p);
        const U256 num = addmod(addmod(x2, x2, p), x2, p);
        lambda = mulmod(num, invmod(addmod(a.y, a.y, p), p), p);
    } else {
        // lambda = (y2 - y1) / (x2 - x1)
        lambda = mulmod(submod(b.y, a.y, p), invmod(submod(b.x, a.x, p), p), p);
    }
    Point r;
    r.inf = false;
    r.x = submod(submod(mulmod(lambda, lambda, p), a.x, p), b.x, p);   // x3 = lambda^2 - x1 - x2
    r.y = submod(mulmod(lambda, submod(a.x, r.x, p), p), a.y, p);      // y3 = lambda (x1 - x3) - y1
    return r;
}

Point mul(const U256& k, const Point& pt) {
    Point result, addend = pt;
    for (int i = 0; i < 256; ++i) {
        if (k.bit(i)) result = add(result, addend);
        addend = add(addend, addend);
    }
    return result;
}

Point pubkey(const U256& priv) {
    const U256 k = modm(priv, N());
    if (k.isZero()) throw std::invalid_argument("private key is 0 (mod n)");
    return mul(k, G());
}

bool onCurve(const Point& pt) {                                // y^2 = x^3 + 7
    if (pt.inf) return false;
    const U256& p = P();
    const U256 lhs = mulmod(pt.y, pt.y, p);
    const U256 rhs = addmod(mulmod(mulmod(pt.x, pt.x, p), pt.x, p), U256::fromU64(7), p);
    return lhs == rhs && cmp(pt.x, p) < 0 && cmp(pt.y, p) < 0;
}

Bytes compressed(const Point& pt) {
    Bytes out(33);
    out[0] = pt.y.isOdd() ? 0x03 : 0x02;
    pt.x.toBytesBE(&out[1]);
    return out;
}

Bytes uncompressedXY(const Point& pt) {
    Bytes out(64);
    pt.x.toBytesBE(&out[0]);
    pt.y.toBytesBE(&out[32]);
    return out;
}

Point parsePubkey(const std::string& hexIn) {
    std::string hex = hexIn;
    Point pt;
    pt.inf = false;
    if (hex.size() == 130 && hex.compare(0, 2, "04") == 0) hex = hex.substr(2);
    if (hex.size() == 128) {
        pt.x = U256::fromHex(hex.substr(0, 64));
        pt.y = U256::fromHex(hex.substr(64, 64));
    } else if (hex.size() == 66 && (hex.compare(0, 2, "02") == 0 || hex.compare(0, 2, "03") == 0)) {
        // y = sqrt(x^3 + 7) = (x^3 + 7)^((p + 1) / 4), p = 3 (mod 4); pick the parity
        const U256& p = P();
        pt.x = U256::fromHex(hex.substr(2));
        const U256 rhs = addmod(mulmod(mulmod(pt.x, pt.x, p), pt.x, p), U256::fromU64(7), p);
        U256 e;
        add(e, p, U256::fromU64(1));
        for (int k = 0; k < 7; ++k) e.w[k] = (e.w[k] >> 2) | (e.w[k + 1] << 30);
        e.w[7] >>= 2;
        pt.y = powmod(rhs, e, p);
        if ((int)pt.y.isOdd() != (hex[1] == '3' ? 1 : 0)) pt.y = submod(U256(), pt.y, p);
    } else {
        throw std::invalid_argument("a public key is 128 hex chars (x || y), 130 (04 || x || y) or 66 (02/03 || x)");
    }
    if (!onCurve(pt)) throw std::invalid_argument("that public key is not a point on secp256k1");
    return pt;
}

U256 combine(const U256& seed, const U256& offset, int variant) {
    const U256& n = N();
    U256 k = addmod(seed, offset, n);
    for (int i = 0; i < variant % 3; ++i) k = mulmod(k, LAMBDA(), n);
    if (variant >= 3) k = submod(U256(), k, n);
    return k;
}

Point combinePublic(const Point& pub, const U256& offset, int variant) {
    static const U256 BETA = U256::fromHex("7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE");
    const U256 off = modm(offset, N());
    Point q = off.isZero() ? pub : add(pub, mul(off, G()));
    for (int i = 0; i < variant % 3; ++i) q.x = mulmod(q.x, BETA, P());
    if (variant >= 3) q.y = submod(U256(), q.y, P());
    return q;
}

} // namespace secp
} // namespace check
