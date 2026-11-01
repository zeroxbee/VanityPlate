// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate frontend: pattern clean-up, validation, the full-address check
// and the odds.
// ============================================================================
#pragma once
#include <string>
#include "types.h"

namespace pattern {

constexpr char WILD = '_';     // any character
constexpr char FILL = '.';     // as many wildcards as fit: the rest is the address end

// Full pattern length per coin (ATOM depends on the chain prefix).
int fullLength(Coin coin, const std::string& hrp);

struct Prepared {
    std::string text;          // padded to the coin's full length, ready for Mode::matching
    std::string notice;        // an auto-correction worth telling the user, or empty
};
// Clean up a user pattern (0x, optional leads, case, one '.', padding,
// position-1 corrections) and validate it. Throws std::invalid_argument
// with the message to show.
Prepared prepare(Coin coin, const std::string& userPattern, const std::string& hrp);

// "Did you mean _?" for patterns written for the old X wildcard; empty if not.
std::string oldWildcardWarning(const std::string& userPattern);

// Does an address (as the search shows it) satisfy the prepared pattern?
// Same rules as the kernels: Base58 letters in either case, hex any case,
// bech32 / base32 exact.
bool matches(Coin coin, const std::string& prepared, const std::string& address);

// The odds / expected-time table, at the reference speed of 1 Gkey/s.
void printOdds(Coin coin, const std::string& prepared, const std::string& hrp);

// Keys to try for one match, on average: 1 / match probability. Monero end
// patterns are two searches: start (spend key) and end (view key), 0 = that
// part has no fixed chars; every other coin has only `start`.
struct Odds { double start = 0, end = 0; };
Odds odds(Coin coin, const std::string& prepared, const std::string& hrp);

// "~1.2h average, 50% by 50.1m, 90% by 2.8h" for that many keys at that speed.
std::string estimate(double keys, double keysPerSecond);

} // namespace pattern
