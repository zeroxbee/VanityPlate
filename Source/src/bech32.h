// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
// Host-side bech32 (BIP173) for SegWit v0 P2WPKH addresses: bc1q + 32 data
// chars + 6 checksum chars. Implemented from the BIP173 specification.
#include <cstdint>
#include <string>
#include <vector>

static const char BECH32_CHARSET[] = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";

static inline uint32_t bech32_polymod(const std::vector<uint8_t>& values) {
    static const uint32_t GEN[5] = { 0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3 };
    uint32_t chk = 1;
    for (uint8_t v : values) {
        uint32_t top = chk >> 25;
        chk = ((chk & 0x1ffffff) << 5) ^ v;
        for (int i = 0; i < 5; ++i)
            if ((top >> i) & 1) chk ^= GEN[i];
    }
    return chk;
}

// 5-bit index of a bech32 char (lowercase), or -1.
static inline int bech32_index(char c) {
    for (int i = 0; i < 32; ++i)
        if (BECH32_CHARSET[i] == c) return i;
    return -1;
}

// bech32 (constant 1) of a 20-byte hash160: hrp + "1" + [witness version] +
// 32 data chars + 6 checksum chars. witness < 0: no version char (Cosmos).
static inline std::string bech32_hash160(const std::string& hrp, const uint8_t hash160[20], int witness) {
    std::vector<uint8_t> data;
    if (witness >= 0) data.push_back((uint8_t)witness);
    uint32_t acc = 0; int bits = 0;
    for (int i = 0; i < 20; ++i) {                // 8-bit -> 5-bit groups (160 bits = 32 groups)
        acc = (acc << 8) | hash160[i]; bits += 8;
        while (bits >= 5) { bits -= 5; data.push_back((uint8_t)((acc >> bits) & 31)); }
    }
    std::vector<uint8_t> values;
    for (char c : hrp) values.push_back((uint8_t)(c >> 5));
    values.push_back(0);
    for (char c : hrp) values.push_back((uint8_t)(c & 31));
    values.insert(values.end(), data.begin(), data.end());
    values.insert(values.end(), 6, 0);
    const uint32_t mod = bech32_polymod(values) ^ 1;
    std::string out = hrp + "1";
    for (uint8_t d : data) out += BECH32_CHARSET[d];
    for (int i = 0; i < 6; ++i) out += BECH32_CHARSET[(mod >> (5 * (5 - i))) & 31];
    return out;
}

// "bc1q..." for a 20-byte hash160 (SegWit v0 P2WPKH: witness version 0 -> 'q').
static inline std::string bech32_p2wpkh(const uint8_t hash160[20]) { return bech32_hash160("bc", hash160, 0); }
