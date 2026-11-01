// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// VanityPlate check module: encodings (see encode.h).
#include "encode.h"
#include <algorithm>
#include <stdexcept>

namespace check {

static const char* B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
static const char* BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";

std::string toHex(const Bytes& b) {
    static const char* digits = "0123456789abcdef";
    std::string s;
    for (uint8_t x : b) { s += digits[x >> 4]; s += digits[x & 15]; }
    return s;
}

Bytes fromHex(const std::string& hex) {
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    if (hex.size() % 2) throw std::invalid_argument("odd number of hex digits");
    Bytes out;
    for (size_t i = 0; i < hex.size(); i += 2) {
        const int hi = val(hex[i]), lo = val(hex[i + 1]);
        if (hi < 0 || lo < 0) throw std::invalid_argument("not a hex digit");
        out.push_back((uint8_t)(hi * 16 + lo));
    }
    return out;
}

std::string base58(const Bytes& b) {
    // Repeated division of the big-endian number by 58.
    Bytes num = b;
    std::string out;
    size_t start = 0;
    while (start < num.size() && num[start] == 0) ++start;
    for (size_t i = start; i < num.size();) {
        uint32_t rem = 0;
        for (size_t j = i; j < num.size(); ++j) {
            const uint32_t cur = rem * 256 + num[j];
            num[j] = (uint8_t)(cur / 58);
            rem = cur % 58;
        }
        out.insert(out.begin(), B58[rem]);
        while (i < num.size() && num[i] == 0) ++i;
    }
    for (size_t i = 0; i < start; ++i) out.insert(out.begin(), '1');
    return out;
}

std::string base58check(const Bytes& payload) {
    Bytes data = payload;
    const Bytes check = sha256d(payload);
    data.insert(data.end(), check.begin(), check.begin() + 4);
    return base58(data);
}

bool base58checkDecode(const std::string& s, Bytes& payload) {
    Bytes num;                                                 // big-endian, grows as needed
    for (char c : s) {
        const char* p = nullptr;
        for (const char* q = B58; *q; ++q) if (*q == c) { p = q; break; }
        if (!p) return false;
        uint32_t carry = (uint32_t)(p - B58);
        for (size_t j = num.size(); j-- > 0;) {
            const uint32_t cur = num[j] * 58u + carry;
            num[j] = (uint8_t)cur;
            carry = cur >> 8;
        }
        while (carry) { num.insert(num.begin(), (uint8_t)carry); carry >>= 8; }
    }
    size_t zeros = 0;
    while (zeros < s.size() && s[zeros] == '1') ++zeros;
    Bytes data(zeros, 0);
    data.insert(data.end(), num.begin(), num.end());
    if (data.size() < 4) return false;
    payload.assign(data.begin(), data.end() - 4);
    const Bytes check = sha256d(payload);
    for (int i = 0; i < 4; ++i) if (check[i] != data[data.size() - 4 + i]) return false;
    return true;
}

static uint32_t bech32Polymod(const std::vector<uint8_t>& values) {
    static const uint32_t GEN[5] = { 0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3 };
    uint32_t chk = 1;
    for (uint8_t v : values) {
        const uint32_t top = chk >> 25;
        chk = ((chk & 0x1ffffff) << 5) ^ v;
        for (int i = 0; i < 5; ++i) if ((top >> i) & 1) chk ^= GEN[i];
    }
    return chk;
}

std::string bech32(const std::string& hrp, const std::vector<uint8_t>& data5) {
    std::vector<uint8_t> values;
    for (char c : hrp) values.push_back((uint8_t)c >> 5);
    values.push_back(0);
    for (char c : hrp) values.push_back((uint8_t)c & 31);
    values.insert(values.end(), data5.begin(), data5.end());
    for (int i = 0; i < 6; ++i) values.push_back(0);
    const uint32_t mod = bech32Polymod(values) ^ 1;
    std::string out = hrp + "1";
    for (uint8_t v : data5) out += BECH32[v];
    for (int i = 0; i < 6; ++i) out += BECH32[(mod >> (5 * (5 - i))) & 31];
    return out;
}

std::vector<uint8_t> to5bit(const Bytes& b) {
    std::vector<uint8_t> out;
    uint32_t acc = 0;
    int bits = 0;
    for (uint8_t x : b) {
        acc = (acc << 8) | x;
        bits += 8;
        while (bits >= 5) { bits -= 5; out.push_back((acc >> bits) & 31); }
    }
    if (bits) out.push_back((acc << (5 - bits)) & 31);
    return out;
}

std::string eip55(const Bytes& addr20) {
    const std::string lower = toHex(addr20);
    const Bytes h = keccak256((const uint8_t*)lower.data(), lower.size());
    std::string out = "0x";
    for (size_t i = 0; i < lower.size(); ++i) {
        const int nibble = (h[i / 2] >> (i % 2 ? 0 : 4)) & 15;
        const char c = lower[i];
        out += (c >= 'a' && nibble >= 8) ? (char)(c - 'a' + 'A') : c;
    }
    return out;
}

std::string wif(uint8_t version, const Bytes& key32) {
    Bytes payload;
    payload.push_back(version);
    payload.insert(payload.end(), key32.begin(), key32.end());
    payload.push_back(0x01);                                   // the public key is used compressed
    return base58check(payload);
}

std::string moneroBase58(const Bytes& b) {
    static const int SIZES[9] = { 0, 2, 3, 5, 6, 7, 9, 10, 11 };    // chars per block of 0..8 bytes
    std::string out;
    for (size_t off = 0; off < b.size(); off += 8) {
        const size_t n = std::min<size_t>(8, b.size() - off);
        uint64_t v = 0;
        for (size_t i = 0; i < n; ++i) v = (v << 8) | b[off + i];
        std::string block(SIZES[n], '1');                            // fixed width: leading '1' = 0
        for (int i = SIZES[n] - 1; i >= 0; --i) { block[i] = B58[v % 58]; v /= 58; }
        out += block;
    }
    return out;
}

std::string base32(const Bytes& b) {
    static const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
    std::string out;
    uint32_t acc = 0;
    int bits = 0;
    for (uint8_t x : b) {
        acc = (acc << 8) | x;
        bits += 8;
        while (bits >= 5) { bits -= 5; out += A[(acc >> bits) & 31]; }
    }
    if (bits) out += A[(acc << (5 - bits)) & 31];
    return out;
}

std::string base64(const Bytes& b) {
    static const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < b.size(); i += 3) {
        const uint32_t n = (uint32_t)b[i] << 16 | (i + 1 < b.size() ? (uint32_t)b[i + 1] << 8 : 0) |
                           (i + 2 < b.size() ? b[i + 2] : 0);
        out += A[(n >> 18) & 63];
        out += A[(n >> 12) & 63];
        out += i + 1 < b.size() ? A[(n >> 6) & 63] : '=';
        out += i + 2 < b.size() ? A[n & 63] : '=';
    }
    return out;
}

uint16_t crc16xmodem(const Bytes& b) {
    uint16_t crc = 0;
    for (uint8_t x : b) {
        crc ^= (uint16_t)(x << 8);
        for (int i = 0; i < 8; ++i) crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
    return crc;
}

std::string strkey(uint8_t version, const Bytes& payload) {
    Bytes v = { version };
    v.insert(v.end(), payload.begin(), payload.end());
    const uint16_t crc = crc16xmodem(v);
    v.push_back((uint8_t)crc);
    v.push_back((uint8_t)(crc >> 8));
    return base32(v);
}

} // namespace check
