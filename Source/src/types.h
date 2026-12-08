// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
#include <cstdint>

// ============================================================================
// Configuration
// ============================================================================
// Fused-step group half-size H — compile-time constant. Each thread covers
// 2H+1 consecutive keys per step with one batch inversion (H+1 elements).
// Override at build time: bash build.sh 128
#define VANITY_GROUP_HALF 256
#define VANITY_MAX_SCORE 40
#define VANITY_MAX_GATE 64        // max hash160 ranges in the BTC prefix gate
#define VANITY_MAX_PATTERN 34     // pattern bytes: BTC 34 Base58 chars, ETH 20 address bytes
#ifndef VANITY_SOL_BATCH
#define VANITY_SOL_BATCH 32        // Solana: candidates per thread per step (one shared inversion; 8: -2.5%, 16: -1.6%)
#endif
#ifndef VANITY_ED_GROUP_HALF
#define VANITY_ED_GROUP_HALF 128  // ed25519 (Monero) step: 2H+1 keys per step, 2H+2 batch elements
                                  // (8 KB scratch per thread; with the 128-register cap and 512-thread
                                  // blocks on an RTX 5080: 64: -5%, 256: -2%, 512: -3%; 1024 doesn't fit
                                  // the 64 KB constant bank)
#endif

// Which coin / address type this run searches (chosen at startup with --coin).
//   BTC  = Bitcoin legacy P2PKH (1...), ETH = Ethereum (and every EVM chain),
//   BC1Q = Bitcoin SegWit v0 P2WPKH (bc1q...),
//   LTC = Litecoin legacy (L...), DOGE = Dogecoin (D...), TRX = Tron (T...):
//   Base58Check with a non-zero version byte (coin_b58v.cuh),
//   XMR = Monero primary address (4...), ed25519 (kernels_ed.cu),
//   SOL = Solana (Base58 of the ed25519 public key; kernels_sol.cu),
//   XLM = Stellar (G...), ALGO = Algorand, EGLD = MultiversX (erd1...): the
//   ed25519 public key in base32 / bech32 (kernels_sol.cu, seed_step<W, true>),
//   ATOM = Cosmos (cosmos1..., or another chain's prefix): bech32 of BTC's
//   hash160 = bc1q's data part, so it runs the bc1q kernel (kernelCoin),
//   ONION = Tor v3 onion service address (base32 of the ed25519 key; kernels_onion.cu),
//   NPUB = Nostr public key (npub1..., bech32 of the secp256k1 x coordinate, no
//   hash; coin_npub.cuh).
enum class Coin { BTC, ETH, BC1Q, LTC, DOGE, TRX, XMR, SOL, XLM, ALGO, EGLD, ATOM, ONION, NPUB };

inline const char* coinLabel(Coin c) {
    switch (c) {
        case Coin::BTC:  return "BTC";
        case Coin::ETH:  return "ETH";
        case Coin::BC1Q: return "BC1Q";
        case Coin::LTC:  return "LTC";
        case Coin::DOGE: return "DOGE";
        case Coin::TRX:  return "TRX";
        case Coin::XMR:  return "XMR";
        case Coin::SOL:  return "SOL";
        case Coin::XLM:  return "XLM";
        case Coin::ALGO: return "ALGO";
        case Coin::EGLD: return "EGLD";
        case Coin::ONION: return "ONION";
        case Coin::NPUB: return "NPUB";
        default:         return "ATOM";
    }
}

// ed25519 coins whose key is a hashed 32-byte seed (SHA-512 + fixed-base
// multiplication per candidate, kernels_sol.cu); -z is a 32-byte master secret.
inline bool isSeedEd(Coin c) { return c == Coin::SOL || c == Coin::XLM || c == Coin::ALGO || c == Coin::EGLD; }
// ... of those, the ones whose address is the raw key in a 5-bit alphabet.
inline bool isBitsEd(Coin c) { return c == Coin::XLM || c == Coin::ALGO || c == Coin::EGLD; }

// Base58Check coins with a non-zero version byte, and that byte.
inline bool isB58v(Coin c) { return c == Coin::LTC || c == Coin::DOGE || c == Coin::TRX; }
inline uint8_t b58Version(Coin c) { return c == Coin::LTC ? 0x30 : c == Coin::DOGE ? 0x1E : 0x41; }
// Coins whose address hash is hash160 of the compressed key (the rest use keccak of x || y).
inline bool usesHash160(Coin c) { return c == Coin::BTC || c == Coin::BC1Q || c == Coin::LTC || c == Coin::DOGE || c == Coin::ATOM; }
// The coin whose GPU kernel / CPU scoring a coin runs: Cosmos addresses carry
// the same 32 data chars as bc1q (only the prefix and checksum differ).
inline Coin kernelCoin(Coin c) { return c == Coin::ATOM ? Coin::BC1Q : c; }

// ============================================================================
// GPU result struct. With k = seed + foundId*2^192 + offset, the matching
// address came from one of the 6 points sharing that EC computation:
//   variant 0: P            -> priv = k
//   variant 1: phi(P)       -> priv = k * lambda       (phi(P) = (beta*x, y))
//   variant 2: phi^2(P)     -> priv = k * lambda^2     (phi^2(P) = (beta^2*x, y))
//   variant 3..5: negations of 0..2, i.e. (x, -y)  -> priv = n - (priv of 0..2)
// (all mod n). NPUB uses 0..2 only (a negation has the same x, the same npub). The engine mode prints it as "Phi: <variant>".
// ============================================================================
struct Result {
    uint32_t found;
    uint32_t foundId;
    uint32_t variant;          // 0..5, see above
    uint64_t offset;           // key offset within thread foundId (see printResult)
    uint8_t  foundHash[20];
};

// ============================================================================
// Seed — 256-bit random offset (4 x uint64_t, little-endian)
// s[0] = low 64 bits, s[3] = high 64 bits
// Thread id scheme: seed[3] + id (threads spread 2^192 apart)
// ============================================================================
struct Seed {
    uint64_t s[4];
};

// ============================================================================
// secp256k1 constants — 4x64-bit little-endian (FieldElement layout)
// Only G_x, G_y, and modulus are hardcoded.
// Derived constants (negGx, negGy, neg2Gy, tripleNegGx) are computed
// at startup by the Dispatcher and uploaded to __constant__ GPU memory.
// ============================================================================
constexpr uint64_t CONST_G_X[4] = {
    0x59F2815B16F81798ULL, 0x029BFCDB2DCE28D9ULL,
    0x55A06295CE870B07ULL, 0x79BE667EF9DCBBACULL
};

constexpr uint64_t CONST_G_Y[4] = {
    0x9C47D08FFB10D4B8ULL, 0xFD17B448A6855419ULL,
    0x5DA4FBFC0E1108A8ULL, 0x483ADA7726A3C465ULL
};

constexpr uint64_t CONST_MODULUS[4] = {
    0xFFFFFFFEFFFFFC2FULL, 0xFFFFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL
};

// GLV endomorphism: phi(P) = (beta * x mod p, y).
// beta is a non-trivial cube root of 1 in F_p.
// Verified by verify_glv.py (beta^3 mod p == 1, phi(P) == lambda*P).
constexpr uint64_t CONST_BETA[4] = {
    0xC1396C28719501EEULL, 0x9CF0497512F58995ULL,
    0x6E64479EAC3434E9ULL, 0x7AE96A2B657C0710ULL
};
