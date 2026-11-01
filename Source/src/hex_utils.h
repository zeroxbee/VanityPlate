// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
#include <cstdint>
#include <string>
#include <sstream>
#include <iomanip>
#include <stdexcept>

// Parse a single hex character to its value (0-15)
inline uint8_t hexCharToNibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    throw std::runtime_error(std::string("Invalid hex char: ") + c);
}

// Parse hex string to bytes (big-endian: first chars = high bytes)
inline void hexToBytes(const std::string& hex, uint8_t* out, size_t len) {
    if (hex.length() != len * 2)
        throw std::runtime_error("Hex string length mismatch");
    for (size_t i = 0; i < len; ++i) {
        out[i] = (hexCharToNibble(hex[i*2]) << 4) | hexCharToNibble(hex[i*2+1]);
    }
}

// Format bytes as hex string
inline std::string toHex(const uint8_t* data, size_t len) {
    std::ostringstream ss;
    ss << std::hex << std::setfill('0');
    for (size_t i = 0; i < len; ++i)
        ss << std::setw(2) << (int)data[i];
    return ss.str();
}

// Parse 128-char hex public key into two 4x64-bit field elements (X, Y)
// Input: 128 hex chars = 64 bytes = X (32 bytes big-endian) + Y (32 bytes big-endian)
// Output: x[4] and y[4] in little-endian 64-bit limbs
inline void parsePublicKey(const std::string& hex, uint64_t x[4], uint64_t y[4]) {
    if (hex.length() != 128)
        throw std::runtime_error("Public key must be 128 hex characters");

    uint8_t bytes[64];
    hexToBytes(hex, bytes, 64);

    // X coordinate: bytes[0..31] big-endian -> 4x64-bit little-endian limbs
    // bytes[0] is MSB, bytes[31] is LSB
    // limbs[0] = bytes[24..31] as uint64_t big-endian
    for (int i = 0; i < 4; ++i) {
        uint64_t limb = 0;
        for (int j = 0; j < 8; ++j) {
            limb = (limb << 8) | bytes[(3 - i) * 8 + j];
        }
        x[i] = limb;
    }

    // Y coordinate: bytes[32..63] big-endian -> 4x64-bit little-endian limbs
    for (int i = 0; i < 4; ++i) {
        uint64_t limb = 0;
        for (int j = 0; j < 8; ++j) {
            limb = (limb << 8) | bytes[32 + (3 - i) * 8 + j];
        }
        y[i] = limb;
    }
}

// Format speed with K/M/G/T suffix, in keys per second: every counted unit is
// one private key whose address was checked (one address per GLV variant for
// the secp256k1 coins, one keypair for the seed coins), not one hash.
inline std::string formatSpeed(double f) {
    const std::string S = " KMGT";
    unsigned int index = 0;
    while (f > 1000.0 && index < S.size() - 1) {
        f /= 1000.0;
        ++index;
    }
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(3) << f << " " << (index ? std::string(1, S[index]) : "") << "key/s";
    return ss.str();
}

// Format 256-bit value (4x64-bit LE limbs) as 64-char hex string (big-endian)
inline std::string formatPrivateKey(const uint64_t limbs[4]) {
    std::ostringstream ss;
    ss << std::hex << std::setfill('0');
    ss << std::setw(16) << limbs[3]
       << std::setw(16) << limbs[2]
       << std::setw(16) << limbs[1]
       << std::setw(16) << limbs[0];
    return ss.str();
}
