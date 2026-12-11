// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate Dispatcher — host-side GPU orchestration
// ============================================================================

#include "dispatcher.h"
#include "cuda_errors.h"
#include <stdexcept>
#include "cpu_worker.h"
#include "kernels.h"
#include "kernels_ed.h"
#include "kernels_xmr_end.h"
#include "kernels_sol.h"
#include "kernels_seed_end.h"
#include "kernels_onion.h"
#include "hex_utils.h"
#include "keygen.h"
#include "precomp.h"
#include "btc_address.h"
#include "bech32.h"

#include <iostream>
#include <iomanip>
#include <sstream>
#include <random>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>

// ============================================================================
// 256-bit arithmetic helpers (host-side, for computing constants)
// ============================================================================
struct U256 {
    uint64_t w[4]; // little-endian: w[0] = low
};

static U256 u256FromLimbs(const uint64_t limbs[4]) {
    U256 r;
    r.w[0] = limbs[0]; r.w[1] = limbs[1]; r.w[2] = limbs[2]; r.w[3] = limbs[3];
    return r;
}

static bool u256_gte(const U256& a, const U256& b) {
    for (int i = 3; i >= 0; --i) {
        if (a.w[i] > b.w[i]) return true;
        if (a.w[i] < b.w[i]) return false;
    }
    return true; // equal
}

static U256 u256_add(const U256& a, const U256& b) {
    U256 r;
    uint64_t carry = 0;
    for (int i = 0; i < 4; ++i) {
        uint64_t sum = a.w[i] + b.w[i];
        uint64_t c1 = (sum < a.w[i]) ? 1ULL : 0ULL;
        uint64_t sum2 = sum + carry;
        uint64_t c2 = (sum2 < sum) ? 1ULL : 0ULL;
        r.w[i] = sum2;
        carry = c1 + c2;
    }
    return r;
}

static U256 u256_sub(const U256& a, const U256& b) {
    U256 r;
    uint64_t borrow = 0;
    for (int i = 0; i < 4; ++i) {
        uint64_t diff = a.w[i] - b.w[i];
        uint64_t b1 = (a.w[i] < b.w[i]) ? 1ULL : 0ULL;
        uint64_t diff2 = diff - borrow;
        uint64_t b2 = (diff < borrow) ? 1ULL : 0ULL;
        r.w[i] = diff2;
        borrow = b1 + b2;
    }
    return r;
}

// a mod p (assuming a < 2p)
static U256 u256_mod(const U256& a, const U256& p) {
    if (u256_gte(a, p)) return u256_sub(a, p);
    return a;
}

// (a + b) mod p
static U256 u256_addmod(const U256& a, const U256& b, const U256& p) {
    U256 sum = u256_add(a, b);
    // Handle carry (sum might be >= 2^256)
    // Simple: if sum < a (overflow), or sum >= p, subtract p
    bool overflow = false;
    for (int i = 3; i >= 0; --i) {
        if (sum.w[i] < a.w[i]) { overflow = true; break; }
        if (sum.w[i] > a.w[i]) break;
    }
    if (overflow || u256_gte(sum, p))
        sum = u256_sub(sum, p);
    return sum;
}

// p - a (mod p), assumes a < p
static U256 u256_negmod(const U256& a, const U256& p) {
    U256 zero = {{0, 0, 0, 0}};
    if (a.w[0] == 0 && a.w[1] == 0 && a.w[2] == 0 && a.w[3] == 0)
        return zero;
    return u256_sub(p, a);
}

// ============================================================================
// Prefix gate for prefix patterns (fixed chars at positions 1..k, wildcards
// after). An address is '1' + the 33 Base58 digits of V = hash160 || checksum
// (192 bits; the kernel's fast encoding uses checksum 0, identical in
// positions 1-27). Its first m digits equal D (as a base-58 number) iff
// D*58^(33-m) <= V < (D+1)*58^(33-m), so hash160 = V >> 32 lies in a known
// range. One range per case combination of the first m chars; the kernel
// compares the top 64 bits of hash160 against them (bounds rounded outward,
// so no match is ever rejected) and runs Base58 only on hashes inside.
// m = the shortest prefix that lets <= 1 in 4096 hashes through, within
// VANITY_MAX_GATE ranges.
// ============================================================================
struct Big256 { uint32_t w[8]; };   // little-endian 32-bit limbs

static void big_muladd(Big256& a, uint32_t mul, uint32_t add) {
    uint64_t carry = add;
    for (int i = 0; i < 8; ++i) {
        uint64_t t = (uint64_t)a.w[i] * mul + carry;
        a.w[i] = (uint32_t)t;
        carry = t >> 32;
    }
}

static void big_sub1(Big256& a) {
    for (int i = 0; i < 8; ++i) {
        if (a.w[i]-- != 0) break;     // stop once nothing borrows
    }
}

static bool computePrefixGate(const Mode& mode, std::vector<uint64_t>& lo, std::vector<uint64_t>& hi,
                              uint8_t& prefixLen, int& gateChars, double& passRate)
{
    static const char B58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    auto digitOf = [](uint8_t c) -> int {
        for (int i = 0; i < 58; ++i) if ((uint8_t)B58[i] == c) return i;
        return -1;
    };

    // Prefix pattern: fixed chars at positions 1..k, nothing fixed after.
    int k = 0;
    while (k + 1 < 34 && mode.data1[k + 1] != 0) ++k;
    if (k == 0) return false;
    for (int pos = k + 1; pos < 34; ++pos)
        if (mode.data1[pos] != 0) return false;

    std::vector<std::vector<int>> choices(k + 1);
    for (int pos = 1; pos <= k; ++pos) {
        choices[pos].push_back(digitOf(mode.data1[pos]));
        int alt = mode.data2[pos] ? digitOf(mode.data2[pos]) : -1;
        if (alt >= 0 && alt != choices[pos][0]) choices[pos].push_back(alt);
    }

    std::vector<uint64_t> bestLo, bestHi;
    int bestM = 0;
    double bestPass = 1.0;
    for (int m = 1; m <= k; ++m) {
        size_t combos = 1;
        for (int pos = 1; pos <= m; ++pos) combos *= choices[pos].size();
        if (combos > VANITY_MAX_GATE) break;

        std::vector<uint64_t> L, H;
        double pass = 0.0;
        for (size_t c = 0; c < combos; ++c) {
            Big256 v = {};
            size_t rem = c;
            for (int pos = 1; pos <= m; ++pos) {
                const std::vector<int>& ch = choices[pos];
                big_muladd(v, 58, (uint32_t)ch[rem % ch.size()]);
                rem /= ch.size();
            }
            Big256 v1 = v;
            big_muladd(v1, 1, 1);                       // D + 1
            for (int i = 0; i < 33 - m; ++i) { big_muladd(v, 58, 0); big_muladd(v1, 58, 0); }
            if (v.w[6] | v.w[7]) continue;              // V >= 2^192: prefix impossible
            // top 64 bits of hash160 = bits 191..128 of V = limbs 5:4
            uint64_t l = ((uint64_t)v.w[5] << 32) | v.w[4];
            uint64_t h;
            if (v1.w[6] | v1.w[7]) {
                h = ~0ULL;
            } else {
                big_sub1(v1);
                h = ((uint64_t)v1.w[5] << 32) | v1.w[4];
            }
            L.push_back(l);
            H.push_back(h);
            pass += ((double)(h - l) + 1.0) / 18446744073709551616.0;
        }
        bestLo = L; bestHi = H; bestM = m; bestPass = pass;
        if (pass <= 1.0 / 4096) break;
    }
    if (bestM == 0) return false;
    lo = bestLo; hi = bestHi;
    prefixLen = (uint8_t)k; gateChars = bestM; passRate = bestPass;
    return true;
}

// ============================================================================
// Prefix gate for Base58Check coins with a non-zero version byte (LTC, DOGE,
// TRX). V = version * 2^192 + hash20 * 2^32 + checksum, always 34 digits. The
// first m digits (position 0 = the version's letter, then the pattern's fixed
// positions 1..m in either case) pin V to [D * 58^(34-m), (D+1) * 58^(34-m));
// clamped to this version's window [ver * 2^192, (ver+1) * 2^192) and with
// ver * 2^192 removed, bits 128..191 are the top 64 bits of hash20 (bounds
// rounded outward, so no match is rejected). k = the fixed run from position
// 1; purePrefix = nothing is fixed after it (then score from the start,
// otherwise the gate is only a prefilter).
// ============================================================================
static int big_cmp(const Big256& a, const Big256& b) {
    for (int i = 7; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
    }
    return 0;
}

static Big256 big_sub(const Big256& a, const Big256& b) {   // a - b, a >= b
    Big256 r; uint64_t borrow = 0;
    for (int i = 0; i < 8; ++i) {
        uint64_t d = (uint64_t)a.w[i] - b.w[i] - borrow;
        r.w[i] = (uint32_t)d;
        borrow = (d >> 63) & 1;
    }
    return r;
}

static bool computeVersionGate(const Mode& mode, uint8_t ver, std::vector<uint64_t>& lo, std::vector<uint64_t>& hi,
                               uint8_t& prefixLen, bool& purePrefix, int& gateChars, double& passRate)
{
    static const char B58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    auto digitOf = [](uint8_t c) -> int {
        for (int i = 0; i < 58; ++i) if ((uint8_t)B58[i] == c) return i;
        return -1;
    };
    int k = 0;
    while (k + 1 < 34 && mode.data1[k + 1] != 0) ++k;
    if (k == 0) return false;
    purePrefix = true;
    for (int pos = k + 1; pos < 34; ++pos)
        if (mode.data1[pos] != 0) purePrefix = false;

    std::vector<std::vector<int>> choices(k + 1);
    for (int pos = 1; pos <= k; ++pos) {
        choices[pos].push_back(digitOf(mode.data1[pos]));
        int alt = mode.data2[pos] ? digitOf(mode.data2[pos]) : -1;
        if (alt >= 0 && alt != choices[pos][0]) choices[pos].push_back(alt);
    }

    // The version's window and its first digit (the same over the whole
    // window for LTC, DOGE and TRX).
    Big256 vmin = {}, vmaxIncl = {};
    vmin.w[6] = ver;
    vmaxIncl.w[6] = ver; for (int i = 0; i < 6; ++i) vmaxIncl.w[i] = 0xFFFFFFFFu;
    Big256 p33 = {}; p33.w[0] = 1;
    for (int i = 0; i < 33; ++i) big_muladd(p33, 58, 0);
    int d0 = 0;
    for (;;) {
        Big256 t = {};
        for (int i = 0; i < 8; ++i) t.w[i] = p33.w[i];
        Big256 next = {};                          // (d0 + 1) * 58^33
        for (int j = 0; j <= d0; ++j) {
            uint64_t carry = 0;
            for (int i = 0; i < 8; ++i) {
                uint64_t s = (uint64_t)next.w[i] + t.w[i] + carry;
                next.w[i] = (uint32_t)s; carry = s >> 32;
            }
        }
        if (big_cmp(next, vmin) > 0) break;
        ++d0;
    }

    std::vector<uint64_t> bestLo, bestHi;
    int bestM = 0;
    for (int m = 1; m <= k; ++m) {
        size_t combos = 1;
        for (int pos = 1; pos <= m; ++pos) combos *= choices[pos].size();
        if (combos > VANITY_MAX_GATE) break;

        std::vector<uint64_t> L, H;
        double pass = 0.0;
        for (size_t c = 0; c < combos; ++c) {
            Big256 v = {};
            v.w[0] = (uint32_t)d0;
            size_t rem = c;
            for (int pos = 1; pos <= m; ++pos) {
                const std::vector<int>& ch = choices[pos];
                big_muladd(v, 58, (uint32_t)ch[rem % ch.size()]);
                rem /= ch.size();
            }
            Big256 v1 = v;
            big_muladd(v1, 1, 1);                      // D + 1
            for (int i = 0; i < 33 - m; ++i) { big_muladd(v, 58, 0); big_muladd(v1, 58, 0); }
            big_sub1(v1);                              // inclusive upper bound
            if (big_cmp(v, vmin) < 0) v = vmin;
            if (big_cmp(v1, vmaxIncl) > 0) v1 = vmaxIncl;
            if (big_cmp(v, v1) > 0) continue;          // outside this version's addresses
            const Big256 x0 = big_sub(v, vmin), x1 = big_sub(v1, vmin);
            const uint64_t l = ((uint64_t)x0.w[5] << 32) | x0.w[4];
            const uint64_t h = ((uint64_t)x1.w[5] << 32) | x1.w[4];
            L.push_back(l);
            H.push_back(h);
            pass += ((double)(h - l) + 1.0) / 18446744073709551616.0;
        }
        bestLo = L; bestHi = H; bestM = m; passRate = pass;
        if (L.empty() || pass <= 1.0 / 4096) break;
    }
    if (bestM == 0) return false;
    lo = bestLo; hi = bestHi;
    prefixLen = (uint8_t)k; gateChars = bestM;
    return true;
}

// ============================================================================
// Monero prefix gate: the first 11 address chars are the Base58 digits of the
// block value v = 0x12 || S[0..6] (kernels_ed.cu), v in [0x12 * 2^56, 0x13 * 2^56).
// The first m + 1 digits (digit 3 = '4', then the pattern's fixed run from
// position 1, either case) pin v to [D * 58^(10-m), (D+1) * 58^(10-m)).
// No overflow: D starts with digit 3, so (D+1) * 58^(10-m) < 4 * 58^10 < 2^61.
// ============================================================================
static bool computeXmrGate(const Mode& mode, std::vector<uint64_t>& lo, std::vector<uint64_t>& hi,
                           int& gateChars, double& passRate)
{
    static const char B58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    auto digitOf = [](uint8_t c) -> int {
        for (int i = 0; i < 58; ++i) if ((uint8_t)B58[i] == c) return i;
        return -1;
    };
    int k = 0;
    while (k + 1 < 11 && mode.data1[k + 1] != 0) ++k;
    if (k == 0) return false;
    std::vector<std::vector<int>> choices(k + 1);
    for (int pos = 1; pos <= k; ++pos) {
        choices[pos].push_back(digitOf(mode.data1[pos]));
        int alt = mode.data2[pos] ? digitOf(mode.data2[pos]) : -1;
        if (alt >= 0 && alt != choices[pos][0]) choices[pos].push_back(alt);
    }
    const uint64_t vmin = 0x12ull << 56, vmax = (0x13ull << 56) - 1;
    std::vector<uint64_t> bestLo, bestHi;
    int bestM = 0;
    for (int m = 1; m <= k; ++m) {
        size_t combos = 1;
        for (int pos = 1; pos <= m; ++pos) combos *= choices[pos].size();
        if (combos > 64) break;
        uint64_t pw = 1;
        for (int i = 0; i < 10 - m; ++i) pw *= 58;
        std::vector<uint64_t> L, H;
        double pass = 0.0;
        for (size_t c = 0; c < combos; ++c) {
            uint64_t D = 3;
            size_t rem = c;
            for (int pos = 1; pos <= m; ++pos) {
                const std::vector<int>& ch = choices[pos];
                D = D * 58 + (uint64_t)ch[rem % ch.size()];
                rem /= ch.size();
            }
            uint64_t l = D * pw, h = (D + 1) * pw - 1;
            if (l < vmin) l = vmin;
            if (h > vmax) h = vmax;
            if (l > h) continue;                      // impossible for a Monero address
            L.push_back(l); H.push_back(h);
            pass += ((double)(h - l) + 1.0) / 72057594037927936.0;   // / 2^56
        }
        bestLo = L; bestHi = H; bestM = m; passRate = pass;
        if (L.empty() || pass <= 1.0 / 4096) break;
    }
    if (bestM == 0) return false;
    lo = bestLo; hi = bestHi; gateChars = bestM;
    return true;
}

// The 11 Base58 chars of a Monero block value (first block of the address).
static std::string xmrBlockChars(uint64_t v) {
    static const char B58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    char out[12] = {};
    for (int k = 10; k >= 0; --k) { out[k] = B58[v % 58]; v /= 58; }
    return std::string(out, 11);
}

// ============================================================================
// Solana prefix gate. N = the public key as a big-endian 256-bit number, with
// a non-zero first byte (N >= 2^248): 44 Base58 digits if N >= 58^43, else 43.
// The first m digits D (the pattern's fixed run from position 0, either case)
// pin N to [D * 58^(L-m), (D+1) * 58^(L-m)) for each length L; clamped to that
// length's range, bits 192..255 give inclusive ranges of the first 8 key
// bytes. 58^44 > 2^256, hence 320-bit arithmetic.
// ============================================================================
struct B320 { uint32_t w[10]; };

static void b320_muladd(B320& a, uint32_t mul, uint32_t add) {
    uint64_t carry = add;
    for (int i = 0; i < 10; ++i) { uint64_t t = (uint64_t)a.w[i] * mul + carry; a.w[i] = (uint32_t)t; carry = t >> 32; }
}
static int b320_cmp(const B320& a, const B320& b) {
    for (int i = 9; i >= 0; --i) if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
    return 0;
}
static void b320_sub1(B320& a) { for (int i = 0; i < 10; ++i) if (a.w[i]-- != 0) break; }

static bool computeSolGate(const Mode& mode, std::vector<uint64_t>& lo, std::vector<uint64_t>& hi,
                           int& gateChars, double& passRate)
{
    static const char B58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    auto digitOf = [](uint8_t c) -> int {
        for (int i = 0; i < 58; ++i) if ((uint8_t)B58[i] == c) return i;
        return -1;
    };
    int k = 0;
    while (k < 20 && mode.data1[k] != 0) ++k;
    if (k == 0) return false;
    std::vector<std::vector<int>> choices(k);
    for (int pos = 0; pos < k; ++pos) {
        choices[pos].push_back(digitOf(mode.data1[pos]));
        int alt = mode.data2[pos] ? digitOf(mode.data2[pos]) : -1;
        if (alt >= 0 && alt != choices[pos][0]) choices[pos].push_back(alt);
    }
    B320 p43 = {}; p43.w[0] = 1;
    for (int i = 0; i < 43; ++i) b320_muladd(p43, 58, 0);
    B320 two248 = {}; two248.w[7] = 1u << 24;
    B320 maxN = {}; for (int i = 0; i < 8; ++i) maxN.w[i] = 0xFFFFFFFFu;    // 2^256 - 1
    B320 p43m1 = p43; b320_sub1(p43m1);
    std::vector<uint64_t> bestLo, bestHi;
    int bestM = 0;
    for (int m = 1; m <= k; ++m) {
        size_t combos = 1;
        for (int pos = 0; pos < m; ++pos) combos *= choices[pos].size();
        if (combos > 64) break;
        std::vector<uint64_t> L, H;
        double pass = 0.0;
        for (size_t c = 0; c < combos; ++c) {
            B320 D = {};
            size_t rem = c;
            for (int pos = 0; pos < m; ++pos) {
                const std::vector<int>& ch = choices[pos];
                b320_muladd(D, 58, (uint32_t)ch[rem % ch.size()]);
                rem /= ch.size();
            }
            for (int len = 44; len >= 43; --len) {
                B320 a = D, b = D;
                b320_muladd(b, 1, 1);                              // D + 1
                for (int i = 0; i < len - m; ++i) { b320_muladd(a, 58, 0); b320_muladd(b, 58, 0); }
                b320_sub1(b);                                      // inclusive
                const B320& lower = (len == 44) ? p43 : two248;
                const B320& upper = (len == 44) ? maxN : p43m1;
                if (b320_cmp(a, lower) < 0) a = lower;
                if (b320_cmp(b, upper) > 0) b = upper;
                if (b320_cmp(a, b) > 0) continue;
                const uint64_t l = ((uint64_t)a.w[7] << 32) | a.w[6];
                const uint64_t h = ((uint64_t)b.w[7] << 32) | b.w[6];
                L.push_back(l); H.push_back(h);
                pass += ((double)(h - l) + 1.0) / 18446744073709551616.0;
            }
        }
        bestLo = L; bestHi = H; bestM = m; passRate = pass;
        if (L.empty() || pass <= 1.0 / 4096) break;
    }
    if (bestM == 0) return false;
    lo = bestLo; hi = bestHi; gateChars = bestM;
    return true;
}

// The first 20 address chars from the first 20 public-key bytes (the rest
// taken as 0, which can't change a 20-char prefix except at an exact carry).
static std::string solPrefixChars(const uint8_t key20[20]) {
    static const char B58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    uint32_t w[8] = {};
    for (int i = 0; i < 20; ++i) w[i / 4] |= (uint32_t)key20[i] << (24 - 8 * (i % 4));
    char dg[44]; int L = 0;
    for (;;) {
        bool zero = true; uint64_t rem = 0;
        for (int i = 0; i < 8; ++i) { uint64_t cur = (rem << 32) | w[i]; w[i] = (uint32_t)(cur / 58); rem = cur % 58; zero &= w[i] == 0; }
        dg[L++] = B58[rem];
        if (zero || L == 44) break;
    }
    std::string s;
    for (int i = L - 1; i >= 0 && (int)s.size() < 20; --i) s += dg[i];
    return s;
}

// Bit-aligned coins (XLM / ALGO / EGLD): the whole pattern as one bit stream
// in key coordinates, words 0..3 = key bits 0..255, word 4 = what follows the
// key (XLM: CRC16; ALGO: 4 checksum bytes + 2 zero pad bits; EGLD: 4 zero pad
// bits + the 30-bit bech32 checksum). T = target, M = mask, E = a 1 at the last
// bit of each fixed char; base = fixed chars entirely inside Stellar's version
// byte 0x30 (always matched; checked for consistency). Prefix-only patterns
// only touch words 0, 1 (kernels_sol.cu bits_score); the rest is
// kernels_seed_end.cu's.
static void computeBits(Coin coin, const Mode& m, uint64_t T[5], uint64_t M[5], uint64_t E[5], uint32_t& base) {
    for (int i = 0; i < 5; ++i) T[i] = M[i] = E[i] = 0;
    base = 0;
    const int off = coin == Coin::XLM ? -8 : 0;           // stream bit of char 0, relative to the key
    const uint32_t ver = 0x30;
    auto set = [](uint64_t a[5], int q) { a[q >> 6] |= 1ull << (63 - (q & 63)); };
    auto pad = [coin](int q) {                            // always-zero bits after the key
        return (coin == Coin::ALGO && q >= 288) || (coin == Coin::EGLD && q >= 256 && q < 260);
    };
    for (int k = 0; k < m.size + m.tailSize; ++k) {
        const bool fixed = k < m.size ? m.data1[k] != 0 : m.tail1[k - m.size] != 0;
        if (!fixed) continue;
        const int v = k < m.size ? m.data2[k] : m.tail2[k - m.size], start = off + 5 * k;
        for (int j = 0; j < 5; ++j) {
            const int q = start + j, bit = (v >> (4 - j)) & 1;
            if (q < 0) {
                if ((int)((ver >> (7 - (q + 8))) & 1) != bit)
                    throw std::runtime_error("no Stellar address can start with this prefix");
                continue;
            }
            if (pad(q)) {
                if (bit) throw std::runtime_error("no address can have this character there (zero pad bits)");
                continue;
            }
            set(M, q);
            if (bit) set(T, q);
        }
        if (start + 4 < 0) ++base;
        else set(E, start + 4);
    }
}

// The CRC16-XModem (Stellar) / bech32 polymod (MultiversX) state after what
// precedes the key in the checksum: the version byte 0x30 / the hrp "erd".
static uint32_t tailState(Coin coin) {
    if (coin == Coin::XLM) {
        uint32_t crc = 0x30u << 8;
        for (int j = 0; j < 8; ++j) crc = ((crc & 0x8000) ? ((crc << 1) ^ 0x1021) : (crc << 1)) & 0xFFFF;
        return crc;
    }
    if (coin == Coin::EGLD) {
        std::vector<uint8_t> hx;
        for (char c : std::string("erd")) hx.push_back((uint8_t)(c >> 5));
        hx.push_back(0);
        for (char c : std::string("erd")) hx.push_back((uint8_t)(c & 31));
        return bech32_polymod(hx);
    }
    return 0;
}

// The first address chars from public-key bytes 0..19 (160 bits).
static std::string bitsPrefixChars(Coin coin, const uint8_t key20[20]) {
    static const char B32[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
    std::vector<uint8_t> bytes;
    if (coin == Coin::XLM) bytes.push_back(0x30);
    bytes.insert(bytes.end(), key20, key20 + 20);
    std::string s = coin == Coin::EGLD ? "erd1" : "";
    const size_t n = coin == Coin::XLM ? 27 : 25;
    for (size_t k = 0; k < n; ++k) {
        int v = 0;
        for (int j = 0; j < 5; ++j) {
            const size_t q = 5 * k + j;
            v = (v << 1) | ((bytes[q >> 3] >> (7 - (q & 7))) & 1);
        }
        s += coin == Coin::EGLD ? BECH32_CHARSET[v] : B32[v];
    }
    return s;
}

// ============================================================================
// Constructor
// ============================================================================
Dispatcher::Dispatcher(Coin coin, const Mode& mode, uint32_t steps,
                       uint32_t blockSize, const std::string& publicKeyHex,
                       bool useCpu, int deviceId)
    : m_coin(coin)
    , m_mode(mode)
    , m_steps(steps)
    , m_blockSize(blockSize)
    , m_useCpu(useCpu)
    , m_deviceId(deviceId)
{
    // Ensure this thread is bound to the requested device. main.cpp already
    // calls cudaSetDevice() before constructing the dispatcher; we re-bind
    // here as a safety net so any new threads (e.g. CPU worker callbacks)
    // pick up the right context.
    cudaSetDevice(m_deviceId);
    // On Linux, CUDA defaults to spin-wait (burns one core).
    // Set VANITY_BLOCKING_SYNC=1 to use OS-level blocking sync instead (~1% perf cost).
#ifndef _WIN32
    if (getenv("VANITY_BLOCKING_SYNC") != nullptr)
        cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
#endif

    m_end = isSeedEd(m_coin) && m_mode.hasTail();
    m_xmrEnd = m_coin == Coin::XMR && m_mode.hasTail();

    parseKey(publicKeyHex);

    // Compute derived constants
    computeConstants();

    // The Base58Check checksum changes the last address positions (see
    // coin_btc.cuh): BTC patterns fixing any position >= 26 run the step kernel
    // that scores with the real checksum.
    if ((m_coin == Coin::BTC || isB58v(m_coin)) && m_mode.name != "benchmark")
        for (int pos = 26; pos < 34; ++pos)
            if (m_mode.data1[pos] != 0) m_btcChecksum = true;
    // bc1q / Cosmos: patterns fixing checksum chars (the address end) run the
    // bech32 checksum kernel (coin_bc1q.cuh).
    if ((isSegwit(m_coin) || m_coin == Coin::ATOM) && m_mode.hasTail()) m_btcChecksum = true;
    // npub: data chars 32..51 are tail 0..19 (plain bits of x), the checksum chars tail 20..25.
    if (m_coin == Coin::NPUB)
        for (int j = 20; j < 26; ++j) if (m_mode.tail1[j]) m_btcChecksum = true;

    // Allocate host result buffer
    m_hostResult.resize(VANITY_MAX_SCORE + 1);
}

// The public key (seed coins: the master secret) and a fresh random start
// offset (public: the frontend adds the reported offset to its secret).
void Dispatcher::parseKey(const std::string& publicKeyHex) {
    // Solana and the other seed coins: the key is the 32-byte master secret;
    // m_pubX = its 4 big-endian words, see kernels_sol.cu
    if (isSeedEd(m_coin)) {
        for (int i = 0; i < 4; ++i) {
            m_pubX[i] = std::stoull(publicKeyHex.substr(16 * i, 16), nullptr, 16);
            m_pubY[i] = 0;
        }
    } else {
        parsePublicKey(publicKeyHex, m_pubX, m_pubY);
    }

    // The random start offset. Public (the final key is secret + offset, and
    // -pubkey prints it), so its quality doesn't protect the key; it comes
    // from the system generator anyway, like everything random in VanityPlate.
    uint8_t b[32];
    secureRandom(b, sizeof b);
    for (int i = 0; i < 4; ++i) {
        m_seed.s[i] = 0;
        for (int k = 0; k < 8; ++k) m_seed.s[i] = (m_seed.s[i] << 8) | b[8 * i + k];
    }
    // Onion: the secret scalar is a0 + 8k (no reduction: Tor stores it as is), and it has to stay below
    // 2^255 with bit 254 set. The host's a0 has bit 253 clear, so k < 2^240 is far inside the margin:
    // the offset's top limb is 0 (k = seed + id * 2^192 + offset < 2^210).
    if (m_coin == Coin::ONION) m_seed.s[3] = 0;
}

Dispatcher::~Dispatcher() {
    if (m_cpuWorker) m_cpuWorker->stop();
    freeDevice();
}

// ============================================================================
// Compute derived secp256k1 constants on host
// ============================================================================
void Dispatcher::computeConstants() {
    U256 p = u256FromLimbs(CONST_MODULUS);
    U256 gx = u256FromLimbs(CONST_G_X);
    U256 gy = u256FromLimbs(CONST_G_Y);

    // negGx = p - Gx
    U256 negGx = u256_negmod(gx, p);
    std::copy(negGx.w, negGx.w + 4, m_negGx);

    // negGy = p - Gy
    U256 negGy = u256_negmod(gy, p);
    std::copy(negGy.w, negGy.w + 4, m_negGy);

    // neg2Gy = p - 2*Gy mod p = -(2*Gy) mod p
    U256 twoGy = u256_addmod(gy, gy, p);
    U256 neg2Gy = u256_negmod(twoGy, p);
    std::copy(neg2Gy.w, neg2Gy.w + 4, m_neg2Gy);

    // tripleNegGx = 3 * negGx mod p
    U256 tripleNegGx = u256_addmod(negGx, negGx, p);
    tripleNegGx = u256_addmod(tripleNegGx, negGx, p);
    std::copy(tripleNegGx.w, tripleNegGx.w + 4, m_tripleNegGx);

    // beta^2 = -beta - 1 (mod p): beta is a primitive cube root of unity, so
    // beta^2 + beta + 1 = 0. phi^2(P) = (beta^2 * x, y).
    U256 one = {{1, 0, 0, 0}};
    U256 beta2 = u256_negmod(u256_addmod(u256FromLimbs(CONST_BETA), one, p), p);
    std::copy(beta2.w, beta2.w + 4, m_beta2);
}

// ============================================================================
// GPU memory allocation
// ============================================================================
void Dispatcher::allocateDevice() {
    // One full wave of resident vanity_step blocks: every thread runs the whole
    // launch, so a partial second wave would leave SMs idle at the end.
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, m_deviceId);
    const bool xmr = (m_coin == Coin::XMR), sol = isSeedEd(m_coin), bits = isBitsEd(m_coin);
    const bool onion = (m_coin == Coin::ONION);
    if (m_xmrEnd && m_blockSize > xmrEndMaxBlockSize()) m_blockSize = xmrEndMaxBlockSize();
    int blocksPerSM = m_end ? endStepBlocksPerSM(bits, m_blockSize)
                    : sol ? solStepBlocksPerSM(bits, m_blockSize) : m_xmrEnd ? xmrEndBlocksPerSM(m_blockSize)
                    : xmr ? edStepBlocksPerSM(m_blockSize) : onion ? onionStepBlocksPerSM(m_blockSize)
                    : stepBlocksPerSM(kernelCoin(m_coin), m_btcChecksum, m_blockSize);
    if (blocksPerSM < 1) {
        // The requested block size needs more registers than an SM has (the
        // kernel's register count depends on the build): use the largest
        // block size that can launch instead of failing.
        uint32_t fit = m_end ? endStepMaxBlockSize(bits) : sol ? solStepMaxBlockSize(bits) : m_xmrEnd ? xmrEndMaxBlockSize()
                     : xmr ? edStepMaxBlockSize() : onion ? onionStepMaxBlockSize()
                     : stepMaxBlockSize(kernelCoin(m_coin), m_btcChecksum);
        std::cout << "Note: block size " << m_blockSize << " can't launch with this build; using "
                  << fit << std::endl;
        m_blockSize = fit;
        blocksPerSM = std::max(1, m_end ? endStepBlocksPerSM(bits, m_blockSize)
                                    : sol ? solStepBlocksPerSM(bits, m_blockSize) : m_xmrEnd ? xmrEndBlocksPerSM(m_blockSize)
                                    : xmr ? edStepBlocksPerSM(m_blockSize) : onion ? onionStepBlocksPerSM(m_blockSize)
                                    : stepBlocksPerSM(kernelCoin(m_coin), m_btcChecksum, m_blockSize));
    }
    m_threads = (uint32_t)(prop.multiProcessorCount * blocksPerSM) * m_blockSize;

    cudaMalloc(&m_dCenters, (size_t)m_threads * 8 * sizeof(uint64_t));
#ifdef VANITY_DEBUG_HITS
    if (xmr) edDebugHitsInit(4000000ULL);
    else     debugHitsInit(4000000ULL);
#endif
    cudaMalloc(&m_dResult, (VANITY_MAX_SCORE + 1) * sizeof(Result));
    // cudaMalloc doesn't clear: the buffer can hold a previous process's results (same GPU memory),
    // which the exact-match kernels (onion, Monero end) would report as a hit in their target slot.
    cudaMemset(m_dResult, 0, (VANITY_MAX_SCORE + 1) * sizeof(Result));
    cudaMalloc(&m_dData1, VANITY_MAX_PATTERN);
    cudaMalloc(&m_dData2, VANITY_MAX_PATTERN);

    // Upload mode data
    cudaMemcpy(m_dData1, m_mode.data1, VANITY_MAX_PATTERN, cudaMemcpyHostToDevice);
    cudaMemcpy(m_dData2, m_mode.data2, VANITY_MAX_PATTERN, cudaMemcpyHostToDevice);

    // Upload precomp table
    m_dPrecomp = uploadPrecomp(g_precomp, 8160);

    // Upload constants (CONST_BETA is the hardcoded GLV cube root, no derivation needed)
    uploadConstants(m_negGx, m_negGy, m_neg2Gy, m_tripleNegGx, CONST_BETA, m_beta2);

    // Upload score matching config to __constant__ memory
    bool scoring = (m_mode.name != "benchmark");

    if (bits) {
        // Stellar / Algorand / MultiversX: a masked compare of the address
        // bits for every key, no gate needed. Prefix only: kernels_sol.cu (the
        // key's first 128 bits); with an end part: kernels_seed_end.cu.
        uint64_t T[5], M[5], E[5];
        uint32_t base = 0;
        computeBits(m_coin, m_mode, T, M, E, base);
        if (m_end) {
            std::cout << "End pattern: scoring the whole address";
            if (M[4]) std::cout << " (incl. checksum chars, computed per key"
                                << (m_coin == Coin::ALGO ? ": Algorand's SHA-512/256, ~10% slower)" : ")");
            std::cout << std::endl;
            const uint32_t kind = m_coin == Coin::XLM ? 0 : m_coin == Coin::ALGO ? 1 : 2;
            endUploadBits(T, M, E, base, kind, tailState(m_coin), m_scoreMax, scoring);
        } else {
            bitsUploadScore(T, M, E, base, m_scoreMax, scoring);
        }
        cudaStreamCreate(&m_stream);
        return;
    }

    if (sol && m_end) {
        // Solana with an end part (kernels_seed_end.cu): the prefix gate as
        // below when the prefix fixes chars, then the suffix from the key's
        // last digits.
        std::vector<uint64_t> gateLo, gateHi;
        int gateChars = 0;
        double gatePass = 1.0;
        uint32_t prefixFixed = 0;
        for (int i = 0; i < 20; ++i) if (m_mode.data1[i]) ++prefixFixed;
        if (scoring && prefixFixed && computeSolGate(m_mode, gateLo, gateHi, gateChars, gatePass)) {
            if (gateLo.empty())
                throw std::runtime_error("no Solana address can start with this prefix");
            std::cout << "Prefix gate: first " << gateChars << " chars, " << gateLo.size()
                      << " ranges, ~1 in " << (uint64_t)(1.0 / std::max(gatePass, 1e-18))
                      << " keys scored" << std::endl;
        } else if (scoring && prefixFixed) {
            std::cout << "Note: the pattern doesn't fix its first char: every key is scored (slower)" << std::endl;
        }
        std::cout << "End pattern: the last " << m_mode.tailSize << " chars of the address" << std::endl;
        uint8_t sfx1[10] = {}, sfx2[10] = {};
        for (int j = 0; j < m_mode.tailSize && j < 10; ++j) { sfx1[j] = m_mode.tail1[j]; sfx2[j] = m_mode.tail2[j]; }
        endUploadSol(m_mode.data1, m_mode.data2, sfx1, sfx2, (uint32_t)m_mode.tailSize, prefixFixed,
                     gateLo.data(), gateHi.data(), (uint32_t)gateLo.size(), m_scoreMax, scoring);
        cudaStreamCreate(&m_stream);
        return;
    }

    if (sol) {
        // Solana (kernels_sol.cu): gate on the first 8 key bytes, then score.
        std::vector<uint64_t> gateLo, gateHi;
        int gateChars = 0;
        double gatePass = 1.0;
        if (scoring && computeSolGate(m_mode, gateLo, gateHi, gateChars, gatePass)) {
            if (gateLo.empty())
                throw std::runtime_error("no Solana address can start with this prefix");
            std::cout << "Prefix gate: first " << gateChars << " chars, " << gateLo.size()
                      << " ranges, ~1 in " << (uint64_t)(1.0 / std::max(gatePass, 1e-18))
                      << " keys scored" << std::endl;
        } else if (scoring) {
            std::cout << "Note: the pattern doesn't fix its first char: every key is scored (slower)" << std::endl;
        }
        solUploadScore(m_mode.data1, m_mode.data2, m_scoreMax, scoring,
                       gateLo.data(), gateHi.data(), (uint32_t)gateLo.size());
        cudaStreamCreate(&m_stream);
        return;
    }

    if (m_xmrEnd) {
        // Monero end pattern (kernels_xmr_end.cu): address chars 77..94 as digits.
        // Only exact matches are reported (see scoreFloor); the stage-1 kernel's
        // constants (kernels_ed.cu) are left alone, its dispatcher may share the GPU.
        static const char B58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
        auto digit = [](uint8_t c) -> uint8_t {
            for (int k = 0; k < 58; ++k) if ((uint8_t)B58[k] == c) return (uint8_t)k;
            return 0xFF;
        };
        uint8_t w1[18], w2[18];
        for (int j = 0; j < 18; ++j) {
            w1[j] = (j < m_mode.tailSize && m_mode.tail1[j]) ? digit(m_mode.tail1[j]) : 0xFF;
            w2[j] = (j < m_mode.tailSize && m_mode.tail1[j] && m_mode.tail2[j]) ? digit(m_mode.tail2[j]) : 0xFF;
        }
        if (!m_xmrSSet) throw std::runtime_error("Monero end patterns need the public spend key (--xmrspend)");
        const int target = m_mode.targetScore();
        if (target < 1 || target > VANITY_MAX_SCORE) throw std::runtime_error("Monero end pattern: bad pattern");
        std::cout << "Monero end pattern: searching the view key (" << target << " fixed chars at the address end)"
                  << std::endl;
        xmrEndUploadPattern(w1, w2, (uint8_t)target, scoring);
        xmrEndUploadSpend(m_xmrS);
        m_allocated = true;
        cudaStreamCreate(&m_stream);
        return;
    }

    if (onion) {
        // Tor v3 onion (kernels_onion.cu): prefix chars as 5-bit values, exact matches only (see scoreFloor).
        uint8_t fixed[ONION_MAX_CHARS] = {}, value[ONION_MAX_CHARS] = {};
        for (int i = 0; i < ONION_MAX_CHARS && i < m_mode.size; ++i) { fixed[i] = m_mode.data1[i] ? 1 : 0; value[i] = m_mode.data2[i]; }
        const int target = m_mode.targetScore();
        if (scoring && (target < 1 || target > VANITY_MAX_SCORE)) throw std::runtime_error("onion: the pattern fixes no character");
        onionUploadPattern(fixed, value, (uint8_t)target, scoring);
        cudaStreamCreate(&m_stream);
        return;
    }

    if (xmr) {
        // Monero (kernels_ed.cu): gate on the first address block, then score.
        std::vector<uint64_t> gateLo, gateHi;
        int gateChars = 0;
        double gatePass = 1.0;
        if (scoring && computeXmrGate(m_mode, gateLo, gateHi, gateChars, gatePass)) {
            if (gateLo.empty())
                throw std::runtime_error("no Monero address can start with this prefix: the second character "
                                         "can only be 2-9, A or B");
            std::cout << "Prefix gate: first " << gateChars << " chars, " << gateLo.size()
                      << " ranges, ~1 in " << (uint64_t)(1.0 / std::max(gatePass, 1e-18))
                      << " keys scored" << std::endl;
        } else if (scoring) {
            std::cout << "Note: no fixed run after the '4': every key is scored (slower)" << std::endl;
        }
        xmrUploadScore(m_mode.data1, m_mode.data2, m_scoreMax, scoring,
                       gateLo.data(), gateHi.data(), (uint32_t)gateLo.size(), 0);
        cudaStreamCreate(&m_stream);
        return;
    }

    if (isB58v(m_coin)) {
        // LTC / DOGE / TRX: versioned Base58 (coin_b58v.cuh). The gate is the
        // prefix filter; lastIter as for BTC.
        uint8_t lastIter = 0;
        for (int i = 1; scoring && i <= 33; ++i)
            if (m_mode.data1[i] != 0) { lastIter = (uint8_t)(33 - i); break; }
        if (m_btcChecksum)
            std::cout << "Pattern fixes the last characters: scoring with real checksums"
                      << (m_mode.data1[27] ? ", pre-filtered on the 7th char from the end" : " (slower)") << std::endl;
        uploadScoreConfig(m_mode.data1, m_mode.data2, m_scoreMax, scoring, 0, 255, lastIter);
        uploadB58Version(b58Version(m_coin));    // after uploadScoreConfig (shares d_scoreData2[0])
        std::vector<uint64_t> gateLo, gateHi;
        uint8_t prefixLen = 0;
        bool purePrefix = false;
        int gateChars = 0;
        double gatePass = 1.0;
        if (scoring && computeVersionGate(m_mode, b58Version(m_coin), gateLo, gateHi, prefixLen,
                                          purePrefix, gateChars, gatePass)) {
            if (gateLo.empty())
                throw std::runtime_error(std::string("no ") + coinLabel(m_coin) + " address can start with this "
                                         "prefix: its leading Base58 digits are out of range for this coin");
            std::cout << "Prefix gate: first " << gateChars << " chars, " << gateLo.size()
                      << " ranges, ~1 in " << (uint64_t)(1.0 / std::max(gatePass, 1e-18))
                      << " hashes " << (purePrefix ? "scored" : "pass the prefilter") << std::endl;
            if (getenv("VANITY_PRINT_GATE"))
                for (size_t i = 0; i < gateLo.size(); ++i)
                    std::cout << "gate " << std::hex << gateLo[i] << " " << gateHi[i] << std::dec << std::endl;
            uploadPrefixGate(gateLo.data(), gateHi.data(), (uint32_t)gateLo.size(), purePrefix ? prefixLen : 0);
        } else {
            uploadPrefixGate(nullptr, nullptr, 0, 0);
        }
        cudaStreamCreate(&m_stream);
        return;
    }

    if (m_coin == Coin::NPUB) {
        // Nostr npub (coin_npub.cuh): the 52 data chars as a mask / value over x, exact
        // matches only (see scoreFloor); the 6 checksum chars through the bech32 checksum.
        uint64_t mask[4] = {}, value[4] = {};
        auto put = [&](int i, uint32_t v) {              // data char i = bits [251 - 5i, 256 - 5i) of x
            for (int b = 0; b < 5; ++b) {
                const int bit = 251 - 5 * i + b;           // char 51: bit -4..0, only bit 0 is real
                if (bit < 0) continue;
                mask[bit >> 6] |= 1ull << (bit & 63);
                if ((v >> b) & 1) value[bit >> 6] |= 1ull << (bit & 63);
            }
        };
        int dataFixed = 0;
        for (int i = 0; i < 32; ++i) if (m_mode.data1[i]) { put(i, m_mode.data2[i]); ++dataFixed; }
        for (int i = 32; i < 52; ++i) if (m_mode.tail1[i - 32]) { put(i, m_mode.tail2[i - 32]); ++dataFixed; }
        uint32_t chkTarget = 0, chkMask = 0;
        for (int j = 0; j < 6; ++j)
            if (m_mode.tail1[20 + j]) {
                chkTarget |= (uint32_t)m_mode.tail2[20 + j] << (5 * (5 - j));
                chkMask |= 31u << (5 * (5 - j));
            }
        std::vector<uint8_t> v;                          // polymod state after the hrp expansion of "npub"
        for (char c : std::string("npub")) v.push_back((uint8_t)(c >> 5));
        v.push_back(0);
        for (char c : std::string("npub")) v.push_back((uint8_t)(c & 31));
        const int target = m_mode.targetScore();
        if (scoring && (target < 1 || target > VANITY_MAX_SCORE)) throw std::runtime_error("npub: the pattern fixes no character");
        uploadScoreConfig(m_mode.data1, m_mode.data2, m_scoreMax, scoring, 0, 255, 0);   // d_scoreEnabled
        uploadNpubPattern(mask, value, bech32_polymod(v), chkTarget, chkMask, (uint32_t)std::max(target, 0));
        if (scoring && m_btcChecksum)
            std::cout << "Pattern fixes checksum characters (the npub end): bech32 checksum per key"
                      << (dataFixed ? " once the other characters match" : " (slower)") << std::endl;
        cudaStreamCreate(&m_stream);
        return;
    }

    if (m_coin != Coin::BTC) {
        // ETH (nibble masks) and BC1Q / ATOM (5-bit fields) compare bits directly:
        // no Base58 filters, no gate.
        uploadScoreConfig(m_mode.data1, m_mode.data2, m_scoreMax, scoring, 0, 255, 0);
        uploadPrefixGate(nullptr, nullptr, 0, 0);
        if (m_btcChecksum) {                              // bc1q / Cosmos with checksum chars
            // polymod state after the hrp expansion (+ bc1q's witness version 0)
            const std::string hrp = isSegwit(m_coin) ? std::string(segwitHrp(m_coin)) : m_mode.hrp;
            std::vector<uint8_t> v;
            for (char c : hrp) v.push_back((uint8_t)(c >> 5));
            v.push_back(0);
            for (char c : hrp) v.push_back((uint8_t)(c & 31));
            if (isSegwit(m_coin)) v.push_back(0);
            uint32_t target = 0, mask = 0, dataFixed = 0;
            for (int j = 0; j < 6; ++j)
                if (m_mode.tail1[j]) {
                    target |= (uint32_t)m_mode.tail2[j] << (5 * (5 - j));
                    mask |= 31u << (5 * (5 - j));
                }
            for (int i = 0; i < 32; ++i) if (m_mode.data1[i]) ++dataFixed;
            uploadBech32Checksum(bech32_polymod(v), target, mask, dataFixed);
            std::cout << "Pattern fixes checksum characters (the address end): bech32 checksum per address"
                      << (dataFixed ? " once the other characters match" : " (slower)") << std::endl;
        }
        cudaStreamCreate(&m_stream);
        return;
    }

    // Compute position-1 pre-filter: hash160[0] range that can produce the target p1 digit.
    // Position-1 digit = floor(hash160_int * 2^32 / 58^32) = floor(hash160[0] / scale)
    // scale = 58^32 / 2^184 ≈ 10.974.  lo = floor(idx*scale), hi = floor((idx+1)*scale)+1.
    uint8_t p1_lo = 0, p1_hi = 255;  // default: accept all (wildcard or benchmark)
    if (scoring && m_mode.data1[1] != 0) {
        static const char B58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
        static const double scale = 10.9740;  // 58^32 / 2^184, computed offline
        int idx = -1;
        for (int k = 0; k < 58; k++) if (B58[k] == (char)m_mode.data1[1]) { idx = k; break; }
        if (idx >= 0 && idx <= 23) {
            p1_lo = (uint8_t)std::floor((double)idx * scale);
            p1_hi = (uint8_t)(std::floor((double)(idx + 1) * scale) + 1);
        } else {
            p1_lo = 255; p1_hi = 0;  // impossible: reject everything
        }
    }

    // Compute lastIter for the early-exit Base58 scoring helper.
    // The Base58 encode produces digits LSB->MSB; iter i produces address
    // index 33-i. We need to iterate up to the SMALLEST fixed index in
    // [1..33]. End-patterns (fixed chars near index 33) -> small lastIter,
    // helper aborts fast. Start-patterns (fixed near index 1) -> lastIter=32,
    // helper iterates fully.
    uint8_t lastIter = 0;
    if (scoring) {
        for (int i = 1; i <= 33; ++i) {
            if (m_mode.data1[i] != 0) {
                lastIter = (uint8_t)(33 - i);
                break;  // first non-zero from idx=1 upward gives the smallest fixed index
            }
        }
    }
    if (m_btcChecksum)
        std::cout << "Pattern fixes the last characters: scoring with real checksums"
                      << (m_mode.data1[27] ? ", pre-filtered on the 7th char from the end" : " (slower)") << std::endl;
    uploadScoreConfig(m_mode.data1, m_mode.data2, m_scoreMax, scoring, p1_lo, p1_hi, lastIter);

    // Prefix patterns: replace the position-1 filter + Base58 with range compares.
    std::vector<uint64_t> gateLo, gateHi;
    uint8_t prefixLen = 0;
    int gateChars = 0;
    double gatePass = 1.0;
    if (scoring && computePrefixGate(m_mode, gateLo, gateHi, prefixLen, gateChars, gatePass)) {
        if (gateLo.empty())
            throw std::runtime_error("no P2PKH address can start with this prefix: its leading "
                                     "Base58 digits are out of range for a 25-byte address");
        std::cout << "Prefix gate: first " << gateChars << " chars, " << gateLo.size()
                  << " ranges, ~1 in " << (uint64_t)(1.0 / std::max(gatePass, 1e-18))
                  << " hashes scored" << std::endl;
        if (getenv("VANITY_PRINT_GATE"))
            for (size_t i = 0; i < gateLo.size(); ++i)
                std::cout << "gate " << std::hex << gateLo[i] << " " << gateHi[i] << std::dec << std::endl;
    } else {
        prefixLen = 0;
        gateLo.clear(); gateHi.clear();
    }
    uploadPrefixGate(gateLo.data(), gateHi.data(), (uint32_t)gateLo.size(), prefixLen);

    // Create CUDA stream
    cudaStreamCreate(&m_stream);
}

void Dispatcher::freeDevice() {
    if (m_dCenters) cudaFree(m_dCenters);
    if (m_dResult) cudaFree(m_dResult);
    if (m_dData1) cudaFree(m_dData1);
    if (m_dData2) cudaFree(m_dData2);
    if (m_dPrecomp) cudaFree(m_dPrecomp);
    if (m_stream) cudaStreamDestroy(m_stream);
    m_dCenters = m_dPrecomp = nullptr;
    m_dResult = nullptr;
    m_dData1 = m_dData2 = nullptr;
    m_stream = nullptr;
}

// ============================================================================
// Init: run init kernel
// ============================================================================
void Dispatcher::initDevice() {
    if (isSeedEd(m_coin)) {                             // stateless: just the fixed-base table
        solBuildTables();
        std::cout << "Fixed-base table: " << solWindowBits() << "-bit windows (" << (256 + solWindowBits() - 1) / solWindowBits()
                  << " additions per key), " << solTableBytes() / (1024 * 1024) << " MB" << std::endl;
        auto e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error("table kernel failed: " + cudaErrorWithHint(e));
        return;
    }
    if (m_coin == Coin::ONION) {
        onionBuildTables();
        onionLaunchInit(m_dCenters, m_seed.s, m_pubX, m_pubY, m_threads, m_blockSize, m_stream);
        cudaStreamSynchronize(m_stream);
        auto e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error("init kernel failed: " + cudaErrorWithHint(e));
        return;
    }
    if (m_coin == Coin::XMR) {
        edBuildTables();
        if (m_xmrEnd) xmrEndBuildTables();
        edLaunchInit(m_dCenters, m_seed.s, m_pubX, m_pubY, m_threads, m_blockSize, m_stream);
        cudaStreamSynchronize(m_stream);
        auto e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error("init kernel failed: " + cudaErrorWithHint(e));
        return;
    }
    // Step tables first (vanity_init uses H*G from them), built on the GPU.
    uint64_t* dTable = nullptr;
    cudaMalloc(&dTable, (size_t)(2 * VANITY_GROUP_HALF + 2) * 4 * sizeof(uint64_t));
    launchBuildTable(m_dPrecomp, dTable, m_stream);
    cudaStreamSynchronize(m_stream);
    uploadStepTables(dTable);
    cudaDeviceSynchronize();
    cudaFree(dTable);

    launchInit(m_dPrecomp, m_dCenters, m_dResult,
               m_seed, m_pubX, m_pubY, m_threads, m_blockSize, m_stream);
    cudaStreamSynchronize(m_stream);

    auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error("init kernel failed: " + cudaErrorWithHint(err));
    }
}

// ============================================================================
// Dispatch one launch of the fused step kernel and read results
// ============================================================================
void Dispatcher::dispatch(uint32_t steps) {
    if (m_end)
        endLaunchStep(isBitsEd(m_coin), m_dResult, m_threads, steps, m_stepBase, m_pubX, m_blockSize, m_stream);
    else if (isSeedEd(m_coin))
        solLaunchStep(isBitsEd(m_coin), m_dResult, m_threads, steps, m_stepBase, m_pubX, m_blockSize, m_stream);
    else if (m_xmrEnd)
        xmrEndLaunchStep(m_dCenters, m_dResult, m_threads, steps, m_stepBase, m_blockSize, m_stream);
    else if (m_coin == Coin::XMR)
        edLaunchStep(m_dCenters, m_dResult, m_threads, steps, m_stepBase, m_blockSize, m_stream);
    else if (m_coin == Coin::ONION)
        onionLaunchStep(m_dCenters, m_dResult, m_threads, steps, m_stepBase, m_blockSize, m_stream);
    else
        launchStep(kernelCoin(m_coin), m_btcChecksum, m_dCenters, m_dResult, m_threads, steps, m_stepBase, m_blockSize, m_stream);

    // Async copy results to host
    cudaMemcpyAsync(m_hostResult.data(), m_dResult,
                    (VANITY_MAX_SCORE + 1) * sizeof(Result),
                    cudaMemcpyDeviceToHost, m_stream);

    cudaStreamSynchronize(m_stream);

    auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error("kernel failed: " + cudaErrorWithHint(err));
    }

    m_stepBase += steps;
    // Each step covers 2H+1 keys per thread, and every point yields 6
    // addresses (P, phi(P), phi^2(P) and their negations).
    // (Monero: one address per point, no GLV.)
    if (isSeedEd(m_coin))
        m_totalHashes += (uint64_t)m_threads * steps * VANITY_SOL_BATCH;
    else if (m_coin == Coin::XMR || m_coin == Coin::ONION)
        m_totalHashes += (uint64_t)m_threads * steps * (2 * VANITY_ED_GROUP_HALF + 1);
    else if (m_coin == Coin::NPUB)                       // 3 npubs per point (x, beta*x, beta^2*x)
        m_totalHashes += (uint64_t)m_threads * steps * (2 * VANITY_GROUP_HALF + 1) * 3;
    else
        m_totalHashes += (uint64_t)m_threads * steps * (2 * VANITY_GROUP_HALF + 1) * 6;
}

// ============================================================================
// Handle results — check for matches
// ============================================================================
void Dispatcher::handleResults() {
    // Check GPU results
    for (int score = VANITY_MAX_SCORE; score > (int)m_scoreMax; --score) {
        Result& r = m_hostResult[score];
        if (r.found > 0) {
            m_scoreMax = (uint8_t)score;
            uploadScoreMax();
            if (m_cpuWorker) m_cpuWorker->updateScoreMax(m_scoreMax);

            if (m_onFound) {                             // frontend: exact matches only, no console line
                if (score >= m_mode.targetScore()) {
                    Found f;
                    resultKey(r, f.offset);
                    f.index = r.offset;
                    f.variant = (int)r.variant;
                    f.score = score;
                    f.shown = formatAddress(r.foundHash);
                    f.cpu = false;
                    m_hit = true;
                    m_onFound(f);
                }
                break;
            }

            printResult(r, score);

            if (score >= m_mode.targetScore()) {
                m_quit = true;
            }
            break;
        }
    }

    // Check CPU results
    if (m_cpuWorker) {
        auto cpuResults = m_cpuWorker->collectResults();
        for (auto& cr : cpuResults) {
            if (cr.score > m_scoreMax) {
                m_scoreMax = cr.score;
                updateScoreMax(m_scoreMax);
                m_cpuWorker->updateScoreMax(m_scoreMax);

                if (m_onFound) {                         // frontend: exact matches only
                    if ((int)cr.score >= m_mode.targetScore()) {
                        Found f;
                        for (int i = 0; i < 4; ++i) f.offset[i] = cr.privKey[i];
                        f.index = 0;
                        f.variant = 0;                   // the CPU worker has no GLV path
                        f.score = cr.score;
                        f.shown = formatAddress(cr.hash);
                        f.cpu = true;
                        m_hit = true;
                        m_onFound(f);
                    }
                    continue;
                }

                // Print in same format as GPU results
                auto seconds = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - m_timeStart).count();

                std::string strPrivate = formatPrivateKey(cr.privKey);
                std::string strAddress = formatAddress(cr.hash);

                // CPU worker doesn't run the GLV double-hash path, so phi=0 always.
                std::cout << "\33[2K\r"
                          << "  Time: " << std::setw(5) << seconds
                          << "s Score: " << std::setw(2) << (int)cr.score
                          << " Private: 0x" << strPrivate
                          << " " << m_mode.transformName()
                          << ": " << strAddress
                          << " Phi: 0"
                          << " [CPU]" << std::endl;

                if ((int)cr.score >= m_mode.targetScore()) {
                    m_quit = true;
                }
            }
        }
    }
}

// ============================================================================
// Address text for a 20-byte hash: BTC P2PKH Base58Check (with checksum), or
// the ETH address as 0x + 40 lowercase hex chars (the frontend adds the checksum
// case when it checks the result).
// ============================================================================
std::string Dispatcher::formatAddress(const uint8_t hash[20]) const {
    if (m_coin == Coin::BTC) return btc_base58check(hash);
    if (isSegwit(m_coin)) return bech32_hash160(segwitHrp(m_coin), hash, 0);
    if (m_coin == Coin::ATOM) return bech32_hash160(m_mode.hrp, hash, -1);
    if (m_coin == Coin::NPUB) {                          // x's top 20 bytes: the first 32 data chars
        std::string out = "npub1";
        uint32_t acc = 0; int bits = 0;
        for (int i = 0; i < 20; ++i) {
            acc = (acc << 8) | hash[i]; bits += 8;
            while (bits >= 5) { out += BECH32_CHARSET[(acc >> (bits - 5)) & 31]; bits -= 5; }
        }
        return out;
    }
    if (isB58v(m_coin)) return btc_base58check(hash, b58Version(m_coin));
    if (m_coin == Coin::SOL) return solPrefixChars(hash);
    if (isBitsEd(m_coin)) return bitsPrefixChars(m_coin, hash);
    if (m_xmrEnd) {                                      // block 7 (8 bytes) + the last block (5), big-endian
        uint64_t v = 0, n = 0;
        for (int i = 0; i < 8; ++i) v = (v << 8) | hash[i];
        for (int i = 8; i < 13; ++i) n = (n << 8) | hash[i];
        static const char B58[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
        char last[8] = {};
        for (int k = 6; k >= 0; --k) { last[k] = B58[n % 58]; n /= 58; }
        return "..." + xmrBlockChars(v) + std::string(last, 7);
    }
    if (m_coin == Coin::ONION) {                         // public key bytes 0..19: the first 32 base32 chars
        static const char B32[] = "abcdefghijklmnopqrstuvwxyz234567";
        std::string out;
        uint32_t acc = 0; int bits = 0;
        for (int i = 0; i < 20; ++i) {
            acc = (acc << 8) | hash[i]; bits += 8;
            while (bits >= 5) { out += B32[(acc >> (bits - 5)) & 31]; bits -= 5; }
        }
        return out;
    }
    if (m_coin == Coin::XMR) {                           // the first block, 8 bytes big-endian
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v = (v << 8) | hash[i];
        return xmrBlockChars(v);
    }
    return "0x" + toHex(hash, 20);
}

// Private key offset = seed + foundId*2^192 + offset: thread foundId starts
// at seed + foundId*2^192 (foundId added to the high limb, as in init) and
// the kernel reports the point's offset within that thread's key range.
void Dispatcher::resultKey(const Result& r, uint64_t res[4]) const {
    uint64_t carry = 0;
    res[0] = m_seed.s[0] + r.offset;
    carry = (res[0] < r.offset) ? 1 : 0;
    res[1] = m_seed.s[1] + carry;
    carry = (res[1] == 0 && carry) ? 1 : 0;
    res[2] = m_seed.s[2] + carry;
    carry = (res[2] == 0 && carry) ? 1 : 0;
    res[3] = m_seed.s[3] + carry + r.foundId;
}

// The current best score to the GPU (results at or below it aren't reported).
// The score to beat when a search starts. 0 (report every better partial
// match), except in frontend mode for Base58 checksum patterns fixing position
// 27: only exact matches matter there, so it starts at the most a hash can
// score without position 27, which turns the checksum pre-filter on from the
// first key (coin_btc.cuh). Same position-0 rule as the kernels.
uint8_t Dispatcher::scoreFloor() const {
    if (m_xmrEnd || m_coin == Coin::ONION || m_coin == Coin::NPUB)   // the kernel reports exact matches only
        return (uint8_t)std::max(0, m_mode.targetScore() - 1);
    if (!m_onFound || !m_btcChecksum || !(m_coin == Coin::BTC || isB58v(m_coin)) || m_mode.data1[27] == 0)
        return 0;
    int s = (m_coin == Coin::BTC) ? (m_mode.data1[0] == (uint8_t)'1' ? 1 : 0) : (m_mode.data1[0] != 0 ? 1 : 0);
    for (int p = 28; p < 34; ++p) s += m_mode.data1[p] != 0 ? 1 : 0;
    return (uint8_t)s;
}

void Dispatcher::setXmrSpend(const uint8_t S[32]) {
    for (int i = 0; i < 32; ++i) m_xmrS[i] = S[i];
    m_xmrSSet = true;
    if (m_allocated) xmrEndUploadSpend(m_xmrS);           // a new spend key between searches
}

void Dispatcher::uploadScoreMax() {
    if (m_end) endUpdateScoreMax(m_scoreMax);
    else if (isSeedEd(m_coin)) solUpdateScoreMax(m_scoreMax);
    else if (m_xmrEnd || m_coin == Coin::ONION || m_coin == Coin::NPUB) {}   // exact matches only: no score to upload
    else if (m_coin == Coin::XMR) xmrUpdateScoreMax(m_scoreMax);
    else                     updateScoreMax(m_scoreMax);  // update GPU __constant__
}

// ============================================================================
// Print a result line (engine mode, -z: Score / Private / Address or Prefix / Phi)
// ============================================================================
void Dispatcher::printResult(const Result& r, int score) {
    auto seconds = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - m_timeStart).count();

    uint64_t res[4];
    resultKey(r, res);

    std::string strPrivate = formatPrivateKey(res);
    if (isSeedEd(m_coin)) {                              // the seed index (the seed is rebuilt from it)
        char buf[17];
        snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)r.offset);
        strPrivate = buf;
    }
    std::string strAddress = formatAddress(r.foundHash);

    // VT100 clear line + print. "Phi: <variant 0..5>" tells the Python
    // wrapper how to turn seed + offset into the key (see Result in types.h).
    std::cout << "\33[2K\r"
              << "  Time: " << std::setw(5) << seconds
              << "s Score: " << std::setw(2) << score
              << " Private: 0x" << strPrivate
              << " " << (m_xmrEnd ? "End" : m_coin == Coin::XMR || m_coin == Coin::ONION || m_coin == Coin::NPUB || isSeedEd(m_coin) ? "Prefix" : m_mode.transformName().c_str())
              << ": " << strAddress
              << " Phi: " << r.variant
              << std::endl;
}

// ============================================================================
// Test only (engine mode, VANITY_COUNT_HITS=<seconds>): count every exact
// match for that long and print "Hit count: <hits> in <keys> keys". The score
// to beat stays at "all but one fixed char", so every exact match lands in its
// result slot (the kernel counts them, Result::found), which is read and
// cleared after each launch. Comparing the rates of patterns that use the
// checksum pre-filter with ones that don't shows whether the filter drops
// real matches.
// ============================================================================
void Dispatcher::countHits(double seconds) {
    prepare();
    m_quit = false;                        // the tuning launches may have found (and stopped on) a match
    const int target = m_mode.targetScore();
    if (target < 1 || target > VANITY_MAX_SCORE) throw std::runtime_error("VANITY_COUNT_HITS needs a pattern");
    m_scoreMax = (uint8_t)(target - 1);
    uploadScoreMax();
    cudaMemsetAsync(m_dResult, 0, (VANITY_MAX_SCORE + 1) * sizeof(Result), m_stream);
    cudaStreamSynchronize(m_stream);
    m_totalHashes = 0;
    m_timeStart = std::chrono::steady_clock::now();
    uint64_t hits = 0;
    while (!m_quit && std::chrono::duration<double>(std::chrono::steady_clock::now() - m_timeStart).count() < seconds) {
        dispatch(m_steps);
        hits += m_hostResult[target].found;
        cudaMemsetAsync(m_dResult, 0, (VANITY_MAX_SCORE + 1) * sizeof(Result), m_stream);
        cudaStreamSynchronize(m_stream);
    }
    std::cout << "Hit count: " << hits << " in " << m_totalHashes << " keys" << std::endl;
}

// ============================================================================
// Print speed to stderr ("Total: <n> <unit>key/s")
// ============================================================================
void Dispatcher::printSpeed() {
    auto now = std::chrono::steady_clock::now();
    double elapsed = m_searchSecs;
    uint64_t hashes = m_searchHashes;
    if (m_inSearch) {
        elapsed += std::chrono::duration<double>(now - m_searchStart).count();
        hashes += m_totalHashes - m_searchHashes0;
    }
    if (elapsed <= 0) return;

    double gpuSpeed = (double)hashes / elapsed;
    uint64_t cpuHashes = m_cpuWorker ? m_cpuWorker->totalHashes() : 0;
    double cpuSpeed = (double)cpuHashes / elapsed;
    double totalSpeed = gpuSpeed + cpuSpeed;
    m_speed = totalSpeed;
    if (m_quiet) return;

    if (m_cpuWorker) {
        std::cerr << "\33[2K\r" << "Total: " << formatSpeed(totalSpeed)
                  << " - GPU" << m_deviceId << ": " << formatSpeed(gpuSpeed)
                  << " - CPU: " << formatSpeed(cpuSpeed) << '\r' << std::flush;
    } else {
        std::cerr << "\33[2K\r" << "Total: " << formatSpeed(gpuSpeed)
                  << " - GPU" << m_deviceId << ": " << formatSpeed(gpuSpeed) << '\r' << std::flush;
    }
}

// ============================================================================
// Main run loop
// ============================================================================
void Dispatcher::prepare() {
    m_scoreMax = scoreFloor();
    std::cout << "Allocating GPU memory..." << std::endl;
    allocateDevice();

    std::cout << "Initializing " << m_threads << " threads, "
              << (isSeedEd(m_coin) ? VANITY_SOL_BATCH : m_coin == Coin::XMR || m_coin == Coin::ONION ? 2 * VANITY_ED_GROUP_HALF + 1 : 2 * VANITY_GROUP_HALF + 1)
              << " keys per step each..." << std::endl;
    initDevice();
    if (m_quit) return;

    // Start CPU workers if enabled
    if (m_useCpu && (m_coin == Coin::XMR || m_coin == Coin::ONION || m_coin == Coin::NPUB || isSeedEd(m_coin))) {
        std::cout << "Note: no CPU worker for " << coinLabel(m_coin) << " (the GPU is >100x faster); -c ignored" << std::endl;
        m_useCpu = false;
    }
    if (m_useCpu && (isSegwit(m_coin) || m_coin == Coin::ATOM) && m_btcChecksum) {
        std::cout << "Note: no CPU worker for checksum patterns (the GPU is >100x faster); -c ignored" << std::endl;
        m_useCpu = false;
    }
    if (m_useCpu) {
        std::cout << "Creating CPU worker..." << std::flush;
        m_cpuWorker = std::make_unique<CpuWorker>(kernelCoin(m_coin), m_mode, m_pubX, m_pubY);
        std::cout << " starting threads..." << std::flush;
        m_cpuWorker->start();
        std::cout << " done." << std::endl;
    }

    std::cout << "Running..." << std::endl;
    m_timeStart = std::chrono::steady_clock::now();
    m_lastSpeedPrint = m_timeStart;

    // Auto-tune steps per launch to ~25 ms: long enough to hide launch/sync
    // overhead, short enough to keep the desktop responsive (this GPU may be
    // driving the display) and far below Windows' ~2 s kernel watchdog.
    // Two 1-step calibration launches; the second is timed (no warm-up effects).
    if (m_steps == 0) {
        dispatch(1);
        handleResults();
        auto t0 = std::chrono::steady_clock::now();
        dispatch(1);
        handleResults();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        m_steps = (uint32_t)std::max(1.0, std::min(4096.0, 25.0 / std::max(ms, 0.01)));
    }
    std::cout << "Steps per launch: " << m_steps << std::endl;

}

bool Dispatcher::search(double seconds) {
    const auto start = std::chrono::steady_clock::now();
    m_inSearch = true;
    m_searchStart = start;
    m_searchHashes0 = m_totalHashes;
    struct Done {                                        // book the time and keys on every way out
        Dispatcher& d;
        ~Done() {
            d.m_searchSecs += std::chrono::duration<double>(std::chrono::steady_clock::now() - d.m_searchStart).count();
            d.m_searchHashes += d.m_totalHashes - d.m_searchHashes0;
            d.m_inSearch = false;
        }
    } done{*this};
#ifdef VANITY_DEBUG_HITS
    // Debug builds stop by themselves after VANITY_DEBUG_SECONDS (default 10)
    // so the hit dump is written on a clean exit.
    const char* dbgSec = getenv("VANITY_DEBUG_SECONDS");
    const double dbgLimit = dbgSec ? atof(dbgSec) : 10.0;
#endif
    while (!m_quit && !m_hit) {
        if (seconds > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >= seconds)
            break;
        dispatch(m_steps);
        if (m_quit) break;
#ifdef VANITY_DEBUG_HITS
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - m_timeStart).count() > dbgLimit)
            m_quit = true;
#endif

        handleResults();

        // Print speed every ~500ms
        auto now = std::chrono::steady_clock::now();
        auto sincePrint = std::chrono::duration_cast<std::chrono::milliseconds>(now - m_lastSpeedPrint).count();
        if (sincePrint >= 500) {
            printSpeed();
            m_lastSpeedPrint = now;
        }
    }
    return m_hit;
}

void Dispatcher::reseed(const std::string& publicKeyHex) {
    parseKey(publicKeyHex);
    m_stepBase = 0;
    m_scoreMax = scoreFloor();
    m_hit = false;
    uploadScoreMax();
    cudaMemset(m_dResult, 0, (VANITY_MAX_SCORE + 1) * sizeof(Result));
    if (m_coin == Coin::XMR) {
        edLaunchInit(m_dCenters, m_seed.s, m_pubX, m_pubY, m_threads, m_blockSize, m_stream);
    } else if (m_coin == Coin::ONION) {
        onionLaunchInit(m_dCenters, m_seed.s, m_pubX, m_pubY, m_threads, m_blockSize, m_stream);
    } else if (!isSeedEd(m_coin)) {                     // secp256k1: new centers from the byte table
        launchInit(m_dPrecomp, m_dCenters, m_dResult,
                   m_seed, m_pubX, m_pubY, m_threads, m_blockSize, m_stream);
    }
    cudaStreamSynchronize(m_stream);
    auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error("re-seed failed: " + cudaErrorWithHint(e));
    if (m_cpuWorker) {                                   // the CPU worker searches from the public key too
        m_cpuWorker->stop();
        m_cpuWorker = std::make_unique<CpuWorker>(kernelCoin(m_coin), m_mode, m_pubX, m_pubY);
        m_cpuWorker->start();
    }
}

void Dispatcher::run() {
    if (const char* count = getenv("VANITY_COUNT_HITS")) { countHits(atof(count)); return; }
    prepare();
    if (m_quit) return;
    search(0);

    // Final speed
    printSpeed();
    std::cerr << std::endl;
#ifdef VANITY_DEBUG_HITS
    const char* dbgOut = getenv("VANITY_DEBUG_OUT");
    if (m_coin == Coin::XMR) edDebugHitsDump(dbgOut ? dbgOut : "debug_hits.txt", m_seed.s, m_totalHashes);
    else                     debugHitsDump(dbgOut ? dbgOut : "debug_hits.txt", m_seed.s, m_totalHashes);
#endif
}
