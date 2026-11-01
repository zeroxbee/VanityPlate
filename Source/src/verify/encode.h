// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate check module: text encodings of keys and addresses.
// ============================================================================
#pragma once
#include <string>
#include "hash.h"

namespace check {

std::string toHex(const Bytes& b);
Bytes fromHex(const std::string& hex);                         // even length, throws on bad input

// Base58 (Bitcoin alphabet): leading zero bytes become '1'.
std::string base58(const Bytes& b);
// Base58Check: base58(payload || first 4 bytes of sha256d(payload)).
std::string base58check(const Bytes& payload);
// Decode Base58Check; returns false on a bad character or checksum.
bool base58checkDecode(const std::string& s, Bytes& payload);

// Bech32 (BIP-173): hrp + "1" + data (5-bit values) + 6-char checksum.
std::string bech32(const std::string& hrp, const std::vector<uint8_t>& data5);
// Regroup bits: 8-bit bytes -> 5-bit values (zero-padded at the end).
std::vector<uint8_t> to5bit(const Bytes& b);

// EIP-55 mixed-case checksum address from 20 address bytes.
std::string eip55(const Bytes& addr20);

// WIF private key (compressed-key flag set): base58check(version || key || 01).
std::string wif(uint8_t version, const Bytes& key32);

// Monero Base58: 8-byte blocks -> 11 chars each, a shorter last block -> fewer.
std::string moneroBase58(const Bytes& b);
// RFC 4648 base32 without padding (Stellar, Algorand) and base64 with padding (PEM).
std::string base32(const Bytes& b);
std::string base64(const Bytes& b);
// CRC-16/XMODEM (Stellar StrKey checksum).
uint16_t crc16xmodem(const Bytes& b);
// Stellar StrKey: base32(version byte || payload || CRC16 little-endian).
std::string strkey(uint8_t version, const Bytes& payload);
// The 2048 BIP-39 English words (verify/bip39.cpp).
extern const char* const BIP39_ENGLISH[2048];

} // namespace check
