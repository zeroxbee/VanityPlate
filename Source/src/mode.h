// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
#include <cstdint>
#include <string>
#include "types.h"

class Mode {
public:
    std::string name;
    // Pattern bytes, VANITY_MAX_PATTERN long, `size` of them used:
    //   BTC (size 34): data1[i] = expected Base58 char (ASCII), 0 = wildcard;
    //                  data2[i] = its other case if that is also Base58, else 0.
    //   ETH (size 20): data1[i] = nibble mask for address byte i,
    //                  data2[i] = expected (masked) value.
    //   BC1Q (size 32): data char i (address position 4 + i): data1[i] = 1 if
    //                  fixed, data2[i] = its 5-bit bech32 value.
    uint8_t data1[VANITY_MAX_PATTERN];
    uint8_t data2[VANITY_MAX_PATTERN];
    int size = 0;
    std::string hrp = "cosmos";   // ATOM: the chain's address prefix (cosmos, osmo, juno, ...)
    // Pattern chars past the prefix window (host only; end patterns run
    // kernels_seed_end.cu):
    //   SOL: the last tailSize address chars, left to right (tail1 = char or 0,
    //        tail2 = its other case or 0)
    //   XLM / ALGO / EGLD: the address chars after the prefix window, to the end
    //        of the address (tail1 = 1 if fixed, tail2 = its 5-bit value)
    //   NPUB: address chars 37..62 (data chars 32..51 + the 6 checksum chars),
    //        1 if fixed / 5-bit value; any fixed checksum char runs vanity_step_npub_cs
    static constexpr int MAX_TAIL = 40;
    uint8_t tail1[MAX_TAIL] = {};
    uint8_t tail2[MAX_TAIL] = {};
    int tailSize = 0;
    bool hasTail() const {
        for (int i = 0; i < tailSize; ++i) if (tail1[i]) return true;
        return false;
    }
    uint8_t minScore;

    // Matching mode from a pattern ('_' = wildcard, 'X' is a normal char;
    // shorter patterns are padded with '_' to the full length; one '.' fills
    // with '_' so the rest is the address end: 1Moon.dead, .dead):
    //   BTC / TRX / LTC / DOGE: 34 Base58 chars, e.g. 1Dead
    //   ETH: 40 hex chars (the address; a leading 0x is dropped)
    //   BC1Q: 42 chars, bc1q + 32 data chars + 6 checksum chars (must be _)
    //   XMR: the first 11 chars; SOL: the first 20 chars, or <prefix>.<suffix>
    //        with up to 10 suffix chars (the address end)
    //   XLM / ALGO / EGLD: the whole address (56 / 58 / erd1 + 58 chars)
    //   ATOM: up to <hrp>1 + 38 chars, like BC1Q (the last 6 = checksum, must be _)
    //   ONION: up to the first 34 of the 56 base32 chars (a-z, 2-7), no '.'
    //   NPUB: up to npub1 + 58 chars (52 data chars + 6 checksum chars), like ATOM;
    //         data chars 32..57 go to tail1/2
    static Mode matching(Coin coin, const std::string& pattern, const std::string& hrp = "cosmos");

    // A pattern with a run of 4+ X's: probably written for the old X wildcard.
    static bool looksLikeOldWildcards(const std::string& pattern);

    // Benchmark mode (no scoring, just measures throughput)
    static Mode benchmark(Coin coin);

    // Score of a complete match: the number of fixed pattern bytes.
    int targetScore() const;

    std::string transformName() const { return "Address"; }
};
