// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate check module: addresses and wallet import lines per coin, from
// a final private key. This is the independent re-derivation every result goes
// through before it is shown.
// ============================================================================
#pragma once
#include <string>
#include <vector>
#include "../types.h"
#include "bignum.h"
#include "hash.h"

namespace check {

// Address of a secp256k1 private key: BTC, LTC, DOGE (legacy Base58Check of
// hash160 of the compressed key), TRX (Base58Check of 0x41 || the Ethereum
// address bytes), ETH (EIP-55), BC1Q (bech32 P2WPKH), ATOM (bech32 of hash160
// with the chain prefix `hrp`), NPUB (Nostr: bech32 "npub" of the x-only key).
std::string secpAddress(Coin coin, const U256& priv, const std::string& hrp = "cosmos");
// The same from a public key (bring-your-own-public-key mode).
namespace secp { struct Point; }
std::string secpAddressOfPub(Coin coin, const secp::Point& pub, const std::string& hrp = "cosmos");

// The lines that tell how to import the key (WIF for the Bitcoin family, hints
// for the wallets, Cosmos: the same key on other chains). `pattern` is the
// prepared search pattern (ATOM notes when it fixes checksum characters).
std::vector<std::string> secpKeyLines(Coin coin, const U256& priv, const std::string& hrp,
                                      const std::string& pattern);

// Monero primary address of a spend secret: Monero Base58 of 0x12 || S || V ||
// first 4 bytes of keccak256(0x12 || S || V). The lines: spend + view secrets.
std::string xmrAddress(const U256& spend);
std::vector<std::string> xmrKeyLines(const U256& spend);
// The first 11 address chars depend on S only (0x12 || S[0..6]): what a
// bring-your-own-public-key result can be checked against.
std::string xmrPrefixOfS(const Bytes& S32);
// End patterns: the view secret is searched on its own (not keccak(spend)).
// The address of two public keys (32 bytes each, as encoded), and the key
// lines for a spend + view secret pair.
std::string xmrAddressOfKeys(const Bytes& S32, const Bytes& V32);
std::string xmrAddress(const U256& spend, const U256& view);
std::vector<std::string> xmrKeyLines(const U256& spend, const U256& view);

// Seed coins: address of a 32-byte ed25519 seed (public key A): SOL Base58(A),
// XLM StrKey G... (0x30 || A), ALGO base32(A || last 4 bytes of SHA-512/256(A)),
// EGLD bech32("erd", A). The lines: each wallet's import format.
std::string seedAddress(Coin coin, const Bytes& seed32);
std::vector<std::string> seedKeyLines(Coin coin, const Bytes& seed32);

// Tor v3 onion services. The secret is Tor's expanded key: a clamped scalar a
// (low 3 bits clear, bit 254 set, bit 255 clear; not reduced mod l) and a
// 32-byte prefix used for signing. Address (56 chars, without ".onion"):
// base32(A | SHA3-256(".onion checksum" | A | 0x03)[:2] | 0x03), lowercase.
bool  onionScalarValid(const U256& a);
Bytes onionPublicKey(const U256& a);                       // A = a*B, encoded (32 bytes)
std::string onionAddressOfPub(const Bytes& pub32);
// The files Tor reads from the HiddenServiceDir: 32-byte header + the 64-byte
// expanded key (a little-endian | prefix), and 32-byte header + A.
Bytes onionSecretKeyFile(const U256& a, const Bytes& prefix32);
Bytes onionPublicKeyFile(const Bytes& pub32);

} // namespace check
