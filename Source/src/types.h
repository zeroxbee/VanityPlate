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
//   DASH (X...), DGB = DigiByte (D..., Dogecoin's version byte), RVN = Ravencoin (R...),
//   PPC = Peercoin (P...), RDD = Reddcoin (R...): Bitcoin clones, versioned
//   Base58Check like LTC (same kernels; the bytes are in b58vParams below),
//   LTC1Q = Litecoin SegWit v0 P2WPKH (ltc1q...): bc1q with the hrp "ltc".
// Append only: the order is the -coin index of the engine mode (main.cpp kCoins).
enum class Coin { BTC, ETH, BC1Q, LTC, DOGE, TRX, XMR, SOL, XLM, ALGO, EGLD, ATOM, ONION, NPUB,
                  DASH, DGB, RVN, PPC, RDD, LTC1Q };
constexpr int kCoinCount = 20;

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
        case Coin::DASH: return "DASH";
        case Coin::DGB:  return "DGB";
        case Coin::RVN:  return "RVN";
        case Coin::PPC:  return "PPC";
        case Coin::RDD:  return "RDD";
        case Coin::LTC1Q: return "LTC1Q";
        default:         return "ATOM";
    }
}

// ed25519 coins whose key is a hashed 32-byte seed (SHA-512 + fixed-base
// multiplication per candidate, kernels_sol.cu); -z is a 32-byte master secret.
inline bool isSeedEd(Coin c) { return c == Coin::SOL || c == Coin::XLM || c == Coin::ALGO || c == Coin::EGLD; }
// ... of those, the ones whose address is the raw key in a 5-bit alphabet.
inline bool isBitsEd(Coin c) { return c == Coin::XLM || c == Coin::ALGO || c == Coin::EGLD; }

// Base58Check coins with a non-zero version byte (Tron and the hash160 clones).
// version = the P2PKH address byte, wif = the private key byte (0 = no WIF:
// Tron), from each coin's own chainparams.cpp (base58Prefixes PUBKEY_ADDRESS /
// SECRET_KEY, mainnet). first = the address's first letter and pos1 = every
// character possible at position 1: both follow from the version byte (34-digit
// window [ver * 2^192, (ver+1) * 2^192), one first digit for all of these;
// tests/reference.py recomputes them). A new clone = one row here + its name in
// app.cpp / main.cpp + its key lines in verify/coins.cpp + verify.py.
struct B58vParams { uint8_t version; uint8_t wif; char first; const char* pos1; };
inline bool isB58v(Coin c) {
    return c == Coin::LTC || c == Coin::DOGE || c == Coin::TRX || c == Coin::DASH || c == Coin::DGB ||
           c == Coin::RVN || c == Coin::PPC || c == Coin::RDD;
}
inline B58vParams b58vParams(Coin c) {
    switch (c) {
        case Coin::LTC:  return { 0x30, 0xB0, 'L', "KLMNPQRSTUVWXYZabcdefghi" };
        case Coin::DOGE: return { 0x1E, 0x9E, 'D', "56789ABCDEFGHJKLMNPQRSTU" };
        case Coin::DASH: return { 0x4C, 0xCC, 'X', "abcdefghijkmnopqrstuvwxyz" };
        case Coin::DGB:  return { 0x1E, 0x80, 'D', "56789ABCDEFGHJKLMNPQRSTU" };   // DOGE's address byte, BTC's WIF byte
        case Coin::RVN:  return { 0x3C, 0x80, 'R', "9ABCDEFGHJKLMNPQRSTUVWXY" };
        case Coin::PPC:  return { 0x37, 0xB7, 'P', "89ABCDEFGHJKLMNPQRSTUVWX" };
        case Coin::RDD:  return { 0x3D, 0xBD, 'R', "YZabcdefghijkmnopqrstuvw" };
        default:         return { 0x41, 0x00, 'T', "9ABCDEFGHJKLMNPQRSTUVWXYZ" };  // TRX
    }
}
inline uint8_t b58Version(Coin c) { return b58vParams(c).version; }
// Bech32 P2WPKH (witness version 0, the 'q' after "1"): bc1q and ltc1q, and their hrp.
inline bool isSegwit(Coin c) { return c == Coin::BC1Q || c == Coin::LTC1Q; }
inline const char* segwitHrp(Coin c) { return c == Coin::LTC1Q ? "ltc" : "bc"; }
// Coins whose address hash is hash160 of the compressed key (the rest use keccak of x || y).
inline bool usesHash160(Coin c) {
    return c == Coin::BTC || isSegwit(c) || c == Coin::ATOM || (isB58v(c) && c != Coin::TRX);
}
// The coin whose GPU kernel / CPU scoring a coin runs: Cosmos and ltc1q
// addresses carry the same 32 data chars as bc1q (only the prefix and checksum differ).
inline Coin kernelCoin(Coin c) { return c == Coin::ATOM || c == Coin::LTC1Q ? Coin::BC1Q : c; }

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
