// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#include "mode.h"
#include "bech32.h"
#include <algorithm>
#include <stdexcept>

// The wildcard is '_' for every coin: it's in none of the address alphabets
// and no shell (cmd, PowerShell, bash, zsh) treats it specially. 'X' / 'x'
// are ordinary characters wherever the alphabet has them.
static constexpr char WILD = '_';
// One '.' = "as many wildcards as fit here": 1Moon.dead = starts with 1Moon and
// ends with dead, .dead = ends with dead.
static constexpr char FILL = '.';

// bech32 coins' fixed lead (bc1q / erd1) is optional in a pattern: '1' and 'b'
// never occur in bech32 data, so a pattern either starts with it or doesn't.
static std::string withLead(const std::string& pattern, const std::string& lead) {
    std::string p = pattern;
    for (auto& c : p) c = (char)tolower((unsigned char)c);
    return p.compare(0, lead.size(), lead) == 0 ? p : lead + p;
}

// The full-length pattern (len chars): short patterns are padded with
// wildcards, a '.' expands so that the part after it ends at fillEnd (the
// address end, or just before a checksum; 0 = this coin scores prefixes only).
static std::string padded(const std::string& pattern, size_t len, const char* what, size_t fillEnd) {
    const size_t dot = pattern.find(FILL);
    if (dot == std::string::npos) {
        if (pattern.size() > len)
            throw std::runtime_error(std::string(what) + " pattern is at most " + std::to_string(len) +
                                     " characters, got " + std::to_string(pattern.size()));
        return pattern + std::string(len - pattern.size(), WILD);
    }
    if (!fillEnd)
        throw std::runtime_error(std::string(what) + " searches score the address prefix only: "
                                 "'.' (an end pattern) isn't supported");
    if (pattern.find(FILL, dot + 1) != std::string::npos)
        throw std::runtime_error("only one '.' per pattern");
    const std::string head = pattern.substr(0, dot), tail = pattern.substr(dot + 1);
    if (head.size() + tail.size() > fillEnd)
        throw std::runtime_error(std::string(what) + " pattern is at most " + std::to_string(fillEnd) +
                                 " characters around the '.', got " + std::to_string(head.size() + tail.size()));
    return head + std::string(fillEnd - head.size() - tail.size(), WILD) + tail + std::string(len - fillEnd, WILD);
}

// ---------------------------------------------------------------- BTC
static const char B58_CHARS[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

static bool isBase58(char c) {
    for (int i = 0; B58_CHARS[i]; i++)
        if (B58_CHARS[i] == c) return true;
    return false;
}

// Return the case-flipped form of c if that form is also a valid Base58
// char; otherwise return 0. Used to make pattern matching case-insensitive
// at the kernel level — see notes in BTC/kernels.cu (score_and_record_b58).
//
// Base58 excludes: 0, O, I, l. So the asymmetric cases are:
//   'i' (lowercase) — uppercase 'I' is excluded -> no alt
//   'L' (uppercase) — lowercase 'l' is excluded -> no alt
//   'o' (lowercase) — uppercase 'O' is excluded -> no alt
// Digits have no case at all.
static uint8_t btc_alt_case(char c) {
    if (c >= 'A' && c <= 'Z') {
        if (c == 'L') return 0;          // 'l' not in Base58
        return (uint8_t)(c + 32);        // upper -> lower
    }
    if (c >= 'a' && c <= 'z') {
        if (c == 'i' || c == 'o') return 0;  // 'I' / 'O' not in Base58
        return (uint8_t)(c - 32);        // lower -> upper
    }
    return 0;  // digits or other — no case pair
}

static Mode btcMatching(const std::string& typed) {
    const std::string pattern = padded(typed, 34, "BTC", 34);
    Mode m;
    m.name = "matching";
    std::fill(m.data1, m.data1 + VANITY_MAX_PATTERN, uint8_t(0));
    std::fill(m.data2, m.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    m.size = 34;

    for (size_t i = 0; i < 34; i++) {
        char c = pattern[i];
        if (c == WILD) {
            m.data1[i] = 0; // wildcard
            m.data2[i] = 0;
        } else {
            if (!isBase58(c))
                throw std::runtime_error(std::string("Invalid Base58 char in pattern: '") + c + "'. No 0, O, I, l.");
            m.data1[i] = (uint8_t)c;
            // Alt-case form (0 if none) — kernel accepts either as a match,
            // giving case-insensitive scoring without doubling the pattern.
            m.data2[i] = btc_alt_case(c);
        }
    }
    m.minScore = 0;
    return m;
}

// ---------------------------------------------------------------- ETH
static int hexVal(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c == WILD) return -1;
    throw std::runtime_error(std::string("Invalid hex char in pattern: '") + c + "'. Valid: 0-9, a-f, _ (wildcard).");
}

// The address without 0x (a leading 0x is dropped), up to 40 hex chars.
static Mode ethMatching(const std::string& typed) {
    const bool has0x = typed.size() >= 2 && typed[0] == '0' && (typed[1] == 'x' || typed[1] == 'X');
    const std::string pattern = padded(has0x ? typed.substr(2) : typed, 40, "ETH", 40);

    Mode m;
    m.name = "matching";
    std::fill(m.data1, m.data1 + VANITY_MAX_PATTERN, uint8_t(0));
    std::fill(m.data2, m.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    m.size = 20;

    for (size_t i = 0; i < 40; i += 2) {
        int hi = hexVal(pattern[i]);
        int lo = (i + 1 < 40) ? hexVal(pattern[i + 1]) : -1;

        uint8_t mask = 0;
        uint8_t val = 0;

        if (hi >= 0) { mask |= 0xF0; val |= (hi << 4); }
        if (lo >= 0) { mask |= 0x0F; val |= lo; }

        m.data1[i / 2] = mask;
        m.data2[i / 2] = val;
    }

    // Count fixed nibbles as minimum score
    int score = 0;
    for (int i = 0; i < 20; ++i) {
        if (m.data1[i] & 0xF0) score++;
        if (m.data1[i] & 0x0F) score++;
    }
    // Start reporting from score 1 so we see progress
    m.minScore = 0;

    return m;
}

// ---------------------------------------------------------------- BC1Q
// bc1q + 32 data chars (5 bits of hash160 each) + 6 checksum chars. Bech32 is
// case-insensitive (addresses are written lowercase), so chars are taken in
// either case.
// The 6 checksum chars (the address end) -> tail1/2 (1 if fixed, 5-bit value);
// patterns that fix any run vanity_step_bc1q_cs.
static void bech32Tail(Mode& m, const std::string& p, size_t from) {
    m.tailSize = 6;
    for (size_t j = 0; j < 6; ++j) {
        const char c = p[from + j];
        if (c == WILD) continue;
        const int v = bech32_index(c);
        if (v < 0)
            throw std::runtime_error(std::string("Invalid bech32 char in pattern: '") + c +
                                     "'. Valid: qpzry9x8gf2tvdw0s3jn54khce6mua7l (no 1, b, i, o).");
        m.tail1[j] = 1;
        m.tail2[j] = (uint8_t)v;
    }
}

// ltc1q: the same with the hrp "ltc" (one char longer lead, same data chars).
static Mode bc1qMatching(Coin coin, const std::string& typed) {
    const std::string lead = std::string(segwitHrp(coin)) + "1q";
    const size_t n = lead.size();
    std::string p = padded(withLead(typed, lead), n + 38, lead.c_str(), n + 38);   // a . fill reaches the address end
    for (auto& c : p) c = (char)tolower((unsigned char)c);
    if (p.compare(0, n, lead) != 0)
        throw std::runtime_error(lead + " pattern must start with " + lead);

    Mode m;
    m.name = "matching";
    std::fill(m.data1, m.data1 + VANITY_MAX_PATTERN, uint8_t(0));
    std::fill(m.data2, m.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    m.size = 32;
    for (size_t i = 0; i < 32; ++i) {
        const char c = p[n + i];
        if (c == WILD) continue;
        const int v = bech32_index(c);
        if (v < 0)
            throw std::runtime_error(std::string("Invalid bech32 char in pattern: '") + c +
                                     "'. Valid: qpzry9x8gf2tvdw0s3jn54khce6mua7l (no 1, b, i, o).");
        m.data1[i] = 1;
        m.data2[i] = (uint8_t)v;
    }
    bech32Tail(m, p, n + 32);
    m.minScore = 0;
    return m;
}

// ---------------------------------------------------------------- ATOM
// Cosmos: <hrp>1 + 32 data chars (hash160, exactly bc1q's data chars, no
// witness version) + 6 checksum chars. Same data layout as BC1Q, so the
// bc1q kernel scores it. The <hrp>1 lead is optional.
static Mode atomMatching(const std::string& typed, const std::string& hrp) {
    const std::string lead = hrp + "1";
    const size_t n = lead.size();
    std::string p = padded(withLead(typed, lead), n + 38, "ATOM", n + 38);   // a . fill reaches the address end
    if (p.compare(0, n, lead) != 0)
        throw std::runtime_error("ATOM pattern must start with " + lead);
    Mode m;
    m.name = "matching";
    m.hrp = hrp;
    std::fill(m.data1, m.data1 + VANITY_MAX_PATTERN, uint8_t(0));
    std::fill(m.data2, m.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    m.size = 32;
    for (size_t i = 0; i < 32; ++i) {
        const char c = p[n + i];
        if (c == WILD) continue;
        const int v = bech32_index(c);
        if (v < 0)
            throw std::runtime_error(std::string("Invalid bech32 char in pattern: '") + c +
                                     "'. Valid: qpzry9x8gf2tvdw0s3jn54khce6mua7l (no 1, b, i, o).");
        m.data1[i] = 1;
        m.data2[i] = (uint8_t)v;
    }
    bech32Tail(m, p, n + 32);
    m.minScore = 0;
    return m;
}

// ---------------------------------------------------------------- NPUB
// Nostr: npub1 + 52 data chars (the x-only public key, 5 bits each) + 6
// checksum chars. Data chars 0..31 -> data1/2 (as bc1q), chars 32..57 ->
// tail1/2 (1 if fixed, 5-bit value; tail 20..25 = the checksum). The npub1
// lead is optional.
static Mode npubMatching(const std::string& typed) {
    std::string p = padded(withLead(typed, "npub1"), 63, "NPUB", 63);   // a . fill reaches the address end
    for (auto& c : p) c = (char)tolower((unsigned char)c);
    if (p.compare(0, 5, "npub1") != 0)
        throw std::runtime_error("npub pattern must start with npub1");
    Mode m;
    m.name = "matching";
    m.hrp = "npub";
    std::fill(m.data1, m.data1 + VANITY_MAX_PATTERN, uint8_t(0));
    std::fill(m.data2, m.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    m.size = 32;
    m.tailSize = 26;
    for (size_t i = 0; i < 58; ++i) {
        const char c = p[5 + i];
        if (c == WILD) continue;
        const int v = bech32_index(c);
        if (v < 0)
            throw std::runtime_error(std::string("Invalid bech32 char in pattern: '") + c +
                                     "'. Valid: qpzry9x8gf2tvdw0s3jn54khce6mua7l (no 1, b, i, o).");
        if (i == 51 && (v & 15))
            throw std::runtime_error("Character 57 of an npub can only be q or s (the key's last bit + 4 zero bits)");
        if (i < 32) { m.data1[i] = 1; m.data2[i] = (uint8_t)v; }
        else        { m.tail1[i - 32] = 1; m.tail2[i - 32] = (uint8_t)v; }
    }
    m.minScore = 0;
    return m;
}

// ---------------------------------------------------------------- LTC / DOGE / TRX / the clones
// Base58 like BTC (same parsing and case rules); position 0 is fixed by the
// version byte (b58vParams: L / D / T / X ...) and must be that letter or a wildcard.
static Mode b58vMatching(Coin coin, const std::string& typed) {
    const char first = b58vParams(coin).first;
    const std::string pattern = padded(typed, 34, coinLabel(coin), 34);
    if (pattern[0] != first && pattern[0] != WILD)
        throw std::runtime_error(std::string(coinLabel(coin)) + " addresses always start with '" + first + "'");
    return btcMatching(pattern);
}

// ---------------------------------------------------------------- XMR
// Monero primary address (95 chars), Bitcoin's Base58 alphabet, either case:
// the start = the first 11 chars (one Base58 block, kernels_ed.cu) -> data1/2,
// the end = the last 18 chars (blocks 7 and 8, kernels_xmr_end.cu) -> tail1/2
// (tail j = address char 77 + j). Chars 11-76 can't be fixed. Position 0 is
// '4' (network byte 0x12). The frontend searches the two parts one after the
// other (start: the spend key, end: the view key); the engine does one.
static Mode xmrMatching(const std::string& typed) {
    const std::string pattern = padded(typed, 95, "XMR", 95);
    if (pattern[0] != '4' && pattern[0] != WILD)
        throw std::runtime_error("Monero addresses always start with '4'");
    for (size_t i = 11; i < 77; ++i)
        if (pattern[i] != WILD)
            throw std::runtime_error("Monero: only the first 11 and the last 18 characters can be fixed");
    Mode m;
    m.name = "matching";
    std::fill(m.data1, m.data1 + VANITY_MAX_PATTERN, uint8_t(0));
    std::fill(m.data2, m.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    m.size = 11;
    for (size_t i = 0; i < 95; i++) {
        const char c = pattern[i];
        if (c == WILD || (i >= 11 && i < 77)) continue;
        if (!isBase58(c))
            throw std::runtime_error(std::string("Invalid Base58 char in pattern: '") + c + "'. No 0, O, I, l.");
        if (i < 11) { m.data1[i] = (uint8_t)c; m.data2[i] = btc_alt_case(c); }
        else        { m.tail1[i - 77] = (uint8_t)c; m.tail2[i - 77] = btc_alt_case(c); }
    }
    m.tailSize = 18;
    m.minScore = 0;
    return m;
}

// ---------------------------------------------------------------- SOL
// Solana address prefix: up to the first 20 chars, Bitcoin's Base58
// alphabet, either case. A leading '1' would need a zero first key byte
// (never scored), so it's rejected.
static Mode solMatching(const std::string& typed) {
    // "<prefix>.<suffix>": the suffix = the last chars of the address (Solana
    // addresses are 43 or 44 chars, so the end is anchored, not a position).
    std::string head = typed, tail;
    const size_t dot = typed.find(FILL);
    if (dot != std::string::npos) {
        if (typed.find(FILL, dot + 1) != std::string::npos)
            throw std::runtime_error("only one '.' per pattern");
        head = typed.substr(0, dot);
        tail = typed.substr(dot + 1);
        if (tail.size() > 10)
            throw std::runtime_error("SOL: at most 10 characters after the '.' (the address end), got " +
                                     std::to_string(tail.size()));
    }
    const std::string pattern = padded(head, 20, "SOL", 0);
    if (pattern[0] == '1')
        throw std::runtime_error("Solana addresses starting with '1' need a zero first key byte: not supported");
    Mode m;
    m.name = "matching";
    std::fill(m.data1, m.data1 + VANITY_MAX_PATTERN, uint8_t(0));
    std::fill(m.data2, m.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    m.size = 20;
    for (size_t i = 0; i < 20; i++) {
        const char c = pattern[i];
        if (c == WILD) continue;
        if (!isBase58(c))
            throw std::runtime_error(std::string("Invalid Base58 char in pattern: '") + c + "'. No 0, O, I, l.");
        m.data1[i] = (uint8_t)c;
        m.data2[i] = btc_alt_case(c);
    }
    m.tailSize = (int)tail.size();
    for (size_t j = 0; j < tail.size(); ++j) {
        const char c = tail[j];
        if (c == WILD) continue;
        if (!isBase58(c))
            throw std::runtime_error(std::string("Invalid Base58 char in pattern: '") + c + "'. No 0, O, I, l.");
        m.tail1[j] = (uint8_t)c;
        m.tail2[j] = btc_alt_case(c);
    }
    m.minScore = 0;
    return m;
}

// ---------------------------------------------------------------- XLM / ALGO / EGLD
// The raw public key in a 5-bit alphabet (5 bits per char), the whole address:
//   XLM:  base32 (RFC 4648) of 0x30 || key || CRC16: 'G', then A-D; 56 chars
//   ALGO: base32 of key || 4 checksum bytes (+ 2 zero pad bits); 58 chars
//   EGLD: erd1 + bech32 of the key (+ 4 zero pad bits) + 6 checksum chars; erd1 + 58
// The prefix window (XLM 27, ALGO / EGLD 25 chars: the key's first 128 bits,
// kernels_sol.cu) goes to data1/2, the rest to tail1/2 (kernels_seed_end.cu);
// [1] = 1 if char i is fixed, [2] = its 5-bit value (EGLD: chars after erd1).
static const char B32_CHARS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";

static Mode bitsMatching(Coin coin, const std::string& typed) {
    const bool egld = coin == Coin::EGLD;
    const size_t chars = coin == Coin::XLM ? 27 : 25, lead = egld ? 4 : 0;
    const size_t full = coin == Coin::XLM ? 56 : 58;     // address chars after the lead
    std::string p = padded(egld ? withLead(typed, "erd1") : typed, full + lead, coinLabel(coin), full + lead);
    for (auto& c : p) c = (char)(egld ? tolower((unsigned char)c) : toupper((unsigned char)c));
    if (egld && p.compare(0, 4, "erd1") != 0)
        throw std::runtime_error("MultiversX addresses start with erd1");
    if (coin == Coin::XLM) {
        if (p[0] != 'G' && p[0] != WILD) throw std::runtime_error("Stellar addresses start with G");
        if (p[1] != WILD && (p[1] < 'A' || p[1] > 'D'))
            throw std::runtime_error("the second character of a Stellar address can only be A, B, C or D");
    }
    Mode m;
    m.name = "matching";
    std::fill(m.data1, m.data1 + VANITY_MAX_PATTERN, uint8_t(0));
    std::fill(m.data2, m.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    m.size = (int)chars;
    m.tailSize = (int)(full - chars);
    for (size_t i = 0; i < full; ++i) {
        const char c = p[lead + i];
        if (c == WILD) continue;
        int v = -1;
        if (egld) v = bech32_index(c);
        else for (int k = 0; k < 32; ++k) if (B32_CHARS[k] == c) v = k;
        if (v < 0)
            throw std::runtime_error(std::string("Invalid char in pattern: '") + c + (egld
                ? "'. Valid: qpzry9x8gf2tvdw0s3jn54khce6mua7l (no 1, b, i, o)."
                : "'. Valid: A-Z and 2-7 (no 0, 1, 8, 9)."));
        // chars that end in always-zero pad bits
        if (coin == Coin::ALGO && i == 57 && (v & 3))
            throw std::runtime_error(std::string("an Algorand address can't end with '") + c +
                                     "': the last character is one of A E I M Q U Y 4");
        if (egld && i == 51 && (v & 15))
            throw std::runtime_error(std::string("character 52 of a MultiversX address (erd1 + 51) can't be '") + c +
                                     "': only q or s (the key's last bit + 4 zero bits)");
        if (i < chars) { m.data1[i] = 1; m.data2[i] = (uint8_t)v; }
        else           { m.tail1[i - chars] = 1; m.tail2[i - chars] = (uint8_t)v; }
    }
    m.minScore = 0;
    return m;
}

// ---------------------------------------------------------------- ONION
// Tor v3 onion address: 56 base32 chars (a-z, 2-7) + ".onion". The first 51
// chars are the public key's y alone (kernels_onion.cu), so prefixes need no
// hash; the search scores up to the first 34 (data1 = 1 if fixed, data2 = the
// 5-bit value). The last chars carry the checksum and the version ('d').
static Mode onionMatching(const std::string& typed) {
    std::string p = padded(typed, 56, "Onion", 0);
    for (auto& c : p) c = (char)tolower((unsigned char)c);
    Mode m;
    m.name = "matching";
    std::fill(m.data1, m.data1 + VANITY_MAX_PATTERN, uint8_t(0));
    std::fill(m.data2, m.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    m.size = 34;
    for (size_t i = 0; i < 56; ++i) {
        const char c = p[i];
        if (c == WILD) continue;
        if (i >= 34) throw std::runtime_error("onion: up to the first 34 characters can be fixed (a prefix search)");
        int v = -1;
        for (int k = 0; k < 32; ++k) if (B32_CHARS[k] == (char)toupper((unsigned char)c)) v = k;
        if (v < 0)
            throw std::runtime_error(std::string("Invalid char in pattern: '") + c + "'. Valid: a-z and 2-7 (no 0, 1, 8, 9).");
        m.data1[i] = 1; m.data2[i] = (uint8_t)v;
    }
    m.minScore = 0;
    return m;
}

// ---------------------------------------------------------------- all coins
// Some tools use 'X' as the wildcard; here a run of X's means literal X's (or
// is invalid), which is almost never what such a pattern meant.
bool Mode::looksLikeOldWildcards(const std::string& pattern) {
    int run = 0;
    for (char c : pattern) {
        run = (c == 'X' || c == 'x') ? run + 1 : 0;
        if (run >= 4) return true;
    }
    return false;
}

Mode Mode::matching(Coin coin, const std::string& pattern, const std::string& hrp) {
    if (coin == Coin::ATOM) return atomMatching(pattern, hrp);
    if (coin == Coin::XMR) return xmrMatching(pattern);
    if (coin == Coin::ONION) return onionMatching(pattern);
    if (coin == Coin::NPUB) return npubMatching(pattern);
    if (coin == Coin::SOL) return solMatching(pattern);
    if (isBitsEd(coin)) return bitsMatching(coin, pattern);
    if (coin == Coin::BTC) return btcMatching(pattern);
    if (isSegwit(coin)) return bc1qMatching(coin, pattern);
    if (isB58v(coin)) return b58vMatching(coin, pattern);
    return ethMatching(pattern);
}

Mode Mode::benchmark(Coin coin) {
    Mode m;
    m.name = "benchmark";
    std::fill(m.data1, m.data1 + VANITY_MAX_PATTERN, uint8_t(0));
    std::fill(m.data2, m.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    m.size = (coin == Coin::BTC || isB58v(coin)) ? 34 : (isSegwit(coin) || coin == Coin::ATOM) ? 32 : (coin == Coin::XMR) ? 11 : (coin == Coin::ONION) ? 34
           : (coin == Coin::XLM) ? 27 : (coin == Coin::ALGO || coin == Coin::EGLD) ? 25 : 20;   // ETH and SOL: 20
    m.minScore = 0;
    return m;
}

int Mode::targetScore() const {
    int n = 0;
    for (int i = 0; i < size; ++i)
        if (data1[i] > 0) ++n;
    for (int i = 0; i < tailSize; ++i)
        if (tail1[i] > 0) ++n;
    return n;
}
