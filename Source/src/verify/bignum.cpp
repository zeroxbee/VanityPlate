// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// VanityPlate check module: 256-bit integers (see bignum.h).
#include "bignum.h"
#include <stdexcept>

namespace check {

static int hexValue(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

U256 U256::fromHex(const std::string& hexIn) {
    std::string hex = hexIn;
    if (hex.size() >= 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) hex = hex.substr(2);
    if (hex.empty() || hex.size() > 64) throw std::invalid_argument("expected 1-64 hex digits");
    U256 r;
    int bitPos = 0;
    for (int i = (int)hex.size() - 1; i >= 0; --i, bitPos += 4) {
        const int v = hexValue(hex[i]);
        if (v < 0) throw std::invalid_argument("not a hex digit");
        r.w[bitPos >> 5] |= (uint32_t)v << (bitPos & 31);
    }
    return r;
}

U256 U256::fromBytesBE(const uint8_t b[32]) {
    U256 r;
    for (int i = 0; i < 32; ++i) r.w[(31 - i) >> 2] |= (uint32_t)b[i] << (8 * ((31 - i) & 3));
    return r;
}

U256 U256::fromBytesLE(const uint8_t b[32]) {
    U256 r;
    for (int i = 0; i < 32; ++i) r.w[i >> 2] |= (uint32_t)b[i] << (8 * (i & 3));
    return r;
}

U256 U256::fromU64(uint64_t v) {
    U256 r;
    r.w[0] = (uint32_t)v;
    r.w[1] = (uint32_t)(v >> 32);
    return r;
}

void U256::toBytesBE(uint8_t out[32]) const {
    for (int i = 0; i < 32; ++i) out[i] = (uint8_t)(w[(31 - i) >> 2] >> (8 * ((31 - i) & 3)));
}

void U256::toBytesLE(uint8_t out[32]) const {
    for (int i = 0; i < 32; ++i) out[i] = (uint8_t)(w[i >> 2] >> (8 * (i & 3)));
}

std::string U256::hex() const {
    static const char* digits = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 64; ++i) s[63 - i] = digits[(w[i >> 3] >> (4 * (i & 7))) & 15];
    return s;
}

bool U256::isZero() const {
    for (uint32_t x : w) if (x) return false;
    return true;
}

int cmp(const U256& a, const U256& b) {
    for (int i = 7; i >= 0; --i) {
        if (a.w[i] < b.w[i]) return -1;
        if (a.w[i] > b.w[i]) return 1;
    }
    return 0;
}

bool operator==(const U256& a, const U256& b) { return cmp(a, b) == 0; }

uint32_t add(U256& r, const U256& a, const U256& b) {
    uint64_t carry = 0;
    for (int i = 0; i < 8; ++i) {
        const uint64_t s = (uint64_t)a.w[i] + b.w[i] + carry;
        r.w[i] = (uint32_t)s;
        carry = s >> 32;
    }
    return (uint32_t)carry;
}

uint32_t sub(U256& r, const U256& a, const U256& b) {
    uint64_t borrow = 0;
    for (int i = 0; i < 8; ++i) {
        const uint64_t d = (uint64_t)a.w[i] - b.w[i] - borrow;
        r.w[i] = (uint32_t)d;
        borrow = (d >> 32) & 1;
    }
    return (uint32_t)borrow;
}

// Bit-by-bit long division, most significant bit first: r = 2r + bit, and
// subtract m whenever r >= m. r stays below 2m < 2^257, so 9 words suffice.
U256 remWords(const uint32_t* x, int n, const U256& m) {
    if (m.isZero()) throw std::invalid_argument("modulus 0");
    uint32_t r[9] = {};
    for (int i = 32 * n - 1; i >= 0; --i) {
        // r = 2r + bit i of x
        for (int k = 8; k > 0; --k) r[k] = (r[k] << 1) | (r[k - 1] >> 31);
        r[0] = (r[0] << 1) | ((x[i >> 5] >> (i & 31)) & 1);
        // if r >= m: r -= m   (m has 8 words; r[8] is the 257th bit)
        bool ge = r[8] != 0;
        if (!ge) {
            ge = true;
            for (int k = 7; k >= 0; --k) {
                if (r[k] != m.w[k]) { ge = r[k] > m.w[k]; break; }
            }
        }
        if (ge) {
            uint64_t borrow = 0;
            for (int k = 0; k < 8; ++k) {
                const uint64_t d = (uint64_t)r[k] - m.w[k] - borrow;
                r[k] = (uint32_t)d;
                borrow = (d >> 32) & 1;
            }
            r[8] -= (uint32_t)borrow;
        }
    }
    U256 out;
    for (int k = 0; k < 8; ++k) out.w[k] = r[k];
    return out;
}

U256 modm(const U256& a, const U256& m) { return remWords(a.w, 8, m); }

U256 addmod(const U256& a, const U256& b, const U256& m) {
    U256 s;
    const uint32_t carry = add(s, a, b);
    uint32_t x[9];
    for (int i = 0; i < 8; ++i) x[i] = s.w[i];
    x[8] = carry;
    return remWords(x, 9, m);
}

U256 submod(const U256& a, const U256& b, const U256& m) {
    const U256 ar = modm(a, m), br = modm(b, m);
    U256 d;
    if (sub(d, ar, br)) add(d, d, m);                         // went negative: add m back
    return d;
}

U256 mulmod(const U256& a, const U256& b, const U256& m) {
    uint32_t p[16] = {};                                       // schoolbook 512-bit product
    for (int i = 0; i < 8; ++i) {
        uint64_t carry = 0;
        for (int j = 0; j < 8; ++j) {
            const uint64_t t = (uint64_t)a.w[i] * b.w[j] + p[i + j] + carry;
            p[i + j] = (uint32_t)t;
            carry = t >> 32;
        }
        p[i + 8] = (uint32_t)carry;
    }
    return remWords(p, 16, m);
}

U256 powmod(const U256& a, const U256& e, const U256& m) {
    U256 result = U256::fromU64(1), base = modm(a, m);
    for (int i = 0; i < 256; ++i) {
        if (e.bit(i)) result = mulmod(result, base, m);
        base = mulmod(base, base, m);
    }
    return result;
}

// Binary extended Euclid (Handbook of Applied Cryptography 14.61, for odd m):
// invariants  x1 * a == u  and  x2 * a == v  (mod m).
static void halveMod(U256& x, const U256& m) {                // x = x / 2 (mod m)
    uint32_t top = 0;
    if (x.isOdd()) top = add(x, x, m);                        // make it even; may carry into bit 256
    for (int k = 0; k < 7; ++k) x.w[k] = (x.w[k] >> 1) | (x.w[k + 1] << 31);
    x.w[7] = (x.w[7] >> 1) | (top << 31);
}

U256 invmod(const U256& a, const U256& m) {
    U256 u = modm(a, m), v = m;
    if (u.isZero()) throw std::invalid_argument("no inverse of 0");
    U256 x1 = U256::fromU64(1), x2;
    const U256 one = U256::fromU64(1);
    while (u != one && v != one) {
        while (!u.isOdd()) {
            for (int k = 0; k < 7; ++k) u.w[k] = (u.w[k] >> 1) | (u.w[k + 1] << 31);
            u.w[7] >>= 1;
            halveMod(x1, m);
        }
        while (!v.isOdd()) {
            for (int k = 0; k < 7; ++k) v.w[k] = (v.w[k] >> 1) | (v.w[k + 1] << 31);
            v.w[7] >>= 1;
            halveMod(x2, m);
        }
        if (cmp(u, v) >= 0) { sub(u, u, v); x1 = submod(x1, x2, m); }
        else                { sub(v, v, u); x2 = submod(x2, x1, m); }
    }
    return u == one ? x1 : x2;
}

} // namespace check
