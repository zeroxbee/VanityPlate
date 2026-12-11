// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// VanityPlate frontend: patterns (see pattern.h).
#include "pattern.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>

namespace pattern {

static const std::string B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
static const std::string BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";
static const std::string B32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
// Base58 chars possible at position 1 (the version byte pins the top digits).
// (Tron, Litecoin and the other versioned coins: b58vParams in types.h.)
static const std::string BTC_POS1 = "123456789ABCDEFGHJKLMNPQ";
static const std::string XMR_POS1 = "23456789AB";
// Monero end patterns (kernels_xmr_end.cu): char 88 (the 7th from the end) is
// the top digit of a 5-byte block, 0..28; char 77 (the 18th) of an 8-byte
// block, 0..42. Their odds: 2^40 / 58^6 and 2^64 / 58^10 per accepted form.
static const std::string XMR_POS88 = "123456789ABCDEFGHJKLMNPQRSTUV";
static const std::string XMR_POS77 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghij";
constexpr double XMR_ODDS88 = 28.8822, XMR_ODDS77 = 42.8193;
constexpr int SOL_PREFIX = 20, SOL_SUFFIX = 10;

static bool in(const std::string& set, char c) { return set.find(c) != std::string::npos; }
static std::string lower(std::string s) { for (auto& c : s) c = (char)std::tolower((unsigned char)c); return s; }
static std::string upper(std::string s) { for (auto& c : s) c = (char)std::toupper((unsigned char)c); return s; }
static char swapcase(char c) { return std::isupper((unsigned char)c) ? (char)std::tolower((unsigned char)c) : (char)std::toupper((unsigned char)c); }

static const char* coinName(Coin coin) {
    switch (coin) {
        case Coin::ETH:  return "Ethereum";
        case Coin::BTC:  return "Bitcoin";
        case Coin::TRX:  return "Tron";
        case Coin::LTC:  return "Litecoin (legacy L...)";
        case Coin::DOGE: return "Dogecoin";
        case Coin::SOL:  return "Solana";
        case Coin::XLM:  return "Stellar";
        case Coin::ALGO: return "Algorand";
        case Coin::EGLD: return "MultiversX (EGLD)";
        case Coin::XMR:  return "Monero (primary address 4...)";
        case Coin::BC1Q: return "Bitcoin SegWit (bc1q, P2WPKH)";
        case Coin::ATOM: return "Cosmos (ATOM)";
        case Coin::ONION: return "Tor onion service (v3 .onion)";
        case Coin::NPUB: return "Nostr public key (npub)";
        case Coin::DASH: return "Dash";
        case Coin::DGB:  return "DigiByte (legacy D...)";
        case Coin::RVN:  return "Ravencoin";
        case Coin::PPC:  return "Peercoin (legacy P...)";
        case Coin::RDD:  return "Reddcoin (legacy R...)";
        case Coin::LTC1Q: return "Litecoin SegWit (ltc1q, P2WPKH)";
    }
    return "?";
}

int fullLength(Coin coin, const std::string& hrp) {
    switch (coin) {
        case Coin::ETH:  return 40;
        case Coin::SOL:  return 20;                               // the address prefix (+ '.' + suffix)
        case Coin::XLM:  return 56;
        case Coin::ALGO: return 58;
        case Coin::EGLD: return 62;                               // erd1 + 58
        case Coin::XMR:  return 95;                               // start: chars 0-10, end: 77-94
        case Coin::BC1Q: return 42;
        case Coin::LTC1Q: return 43;                              // ltc1q + 32 data + 6 checksum chars
        case Coin::ATOM: return (int)hrp.size() + 1 + 38;
        case Coin::ONION: return 56;                              // 56 base32 chars (+ ".onion")
        case Coin::NPUB: return 63;                               // npub1 + 52 data + 6 checksum chars
        default:         return 34;                               // BTC and the versioned Base58 coins
    }
}

// bc1q / ltc1q: the hrp + "1" + the witness version char q.
static std::string segwitLead(Coin coin) { return std::string(segwitHrp(coin)) + "1q"; }

// Where the part after a '.' ends: the address end (0 = prefix-only coins).
static int fillEnd(Coin coin, const std::string& hrp) {
    if (coin == Coin::ONION) return 0;                       // prefixes only (the end carries the checksum)
    return fullLength(coin, hrp);
}

static std::string pos1Set(Coin coin) {
    if (isB58v(coin)) return b58vParams(coin).pos1;
    return coin == Coin::XMR ? XMR_POS1 : BTC_POS1;
}

static char firstChar(Coin coin) {
    if (isB58v(coin)) return b58vParams(coin).first;
    return coin == Coin::XMR ? '4' : '1';
}

static std::string sortedB58(const std::string& set) {
    std::string out;
    for (char c : B58) if (in(set, c)) out += c;
    return out;
}

// --------------------------------------------------------------- clean-up
static std::string expand(Coin coin, std::string p, const std::string& hrp) {
    if (coin == Coin::ETH && p.size() >= 2 && p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) p = p.substr(2);
    if (isSegwit(coin) || coin == Coin::EGLD || coin == Coin::ATOM || coin == Coin::NPUB) {
        p = lower(p);
        const std::string lead = isSegwit(coin) ? segwitLead(coin) : coin == Coin::EGLD ? "erd1" : coin == Coin::NPUB ? "npub1" : hrp + "1";
        if (p.compare(0, lead.size(), lead) != 0) p = lead + p;   // optional: '1' never occurs in bech32 data
    }
    if (coin == Coin::XLM || coin == Coin::ALGO) p = upper(p);
    if (coin == Coin::ONION) {
        p = lower(p);
        if (p.size() >= 6 && p.compare(p.size() - 6, 6, ".onion") == 0)
            throw std::invalid_argument("leave out \".onion\": the pattern is the start of the address, e.g. -matching cafe");
    }
    const size_t fills = std::count(p.begin(), p.end(), FILL);
    if (coin == Coin::SOL) {
        if (fills == 0) return p + std::string(std::max(0, SOL_PREFIX - (int)p.size()), WILD);
        if (fills > 1) throw std::invalid_argument("only one '.' per pattern");
        const size_t dot = p.find(FILL);
        const std::string head = p.substr(0, dot), tail = p.substr(dot + 1);
        if ((int)head.size() > SOL_PREFIX)
            throw std::invalid_argument("Solana: at most 20 characters before the '.', got " + std::to_string(head.size()));
        if ((int)tail.size() > SOL_SUFFIX)
            throw std::invalid_argument("Solana: at most 10 characters after the '.' (the address end), got " + std::to_string(tail.size()));
        return head + std::string(SOL_PREFIX - head.size(), WILD) + FILL + tail;
    }
    const int full = fullLength(coin, hrp);
    if (fills) {
        const int end = fillEnd(coin, hrp);
        if (!end)
            throw std::invalid_argument(std::string(coinName(coin)) + " searches score the address prefix only: "
                                        "'.' (an end pattern) isn't supported");
        if (fills > 1) throw std::invalid_argument("only one '.' per pattern");
        const size_t dot = p.find(FILL);
        const std::string head = p.substr(0, dot), tail = p.substr(dot + 1);
        if ((int)(head.size() + tail.size()) > end)
            throw std::invalid_argument("at most " + std::to_string(end) + " characters around the '.', got " +
                                        std::to_string(head.size() + tail.size()));
        p = head + std::string(end - head.size() - tail.size(), WILD) + tail;
    }
    if ((int)p.size() < full) p += std::string(full - p.size(), WILD);
    return p;
}

// Position 1 auto-corrections (only the other case is possible there).
static std::string canonicalize(Coin coin, std::string& p) {
    if (p.size() < 2) return "";
    const char c = p[1];
    if (coin == Coin::BTC || isB58v(coin)) {
        const std::string& valid = pos1Set(coin);
        if (c == WILD || in(valid, c)) return "";
        const char flipped = swapcase(c);
        if (in(valid, flipped)) {
            p[1] = flipped;
            return std::string("Note: position 1 char '") + c + "' auto-corrected to '" + flipped +
                   "' ('" + c + "' is impossible at this position).";
        }
    } else if (coin == Coin::XMR) {
        std::string note;
        if (c == 'a' || c == 'b') {
            p[1] = (char)std::toupper((unsigned char)c);
            note = std::string("Note: position 1 char '") + c + "' auto-corrected to '" + p[1] + "'.";
        }
        // The end's limited positions: only the other case can be there.
        for (int pos : { 77, 88 }) {
            if ((int)p.size() <= pos) continue;
            const std::string& valid = pos == 88 ? XMR_POS88 : XMR_POS77;
            const char e = p[pos], flipped = swapcase(e);
            if (e != WILD && !in(valid, e) && in(valid, flipped)) {
                p[pos] = flipped;
                note += std::string(note.empty() ? "" : "\n") + "Note: '" + e + "' (" + std::to_string(95 - pos) +
                        "th char from the end) auto-corrected to '" + flipped + "' ('" + e + "' is impossible there).";
            }
        }
        return note;
    }
    return "";
}

static void validate(Coin coin, const std::string& p, const std::string& hrp) {
    auto fail = [](const std::string& msg) { throw std::invalid_argument(msg); };
    size_t expected = fullLength(coin, hrp);
    if (coin == Coin::SOL && p.find(FILL) != std::string::npos) expected += 1 + p.size() - p.find(FILL) - 1;
    if (p.size() != expected)
        fail("Pattern is at most " + std::to_string(expected) + " characters, got " + std::to_string(p.size()));
    const std::string bech32Msg = "(no 1, b, i, o); _ = any";
    switch (coin) {
        case Coin::ETH:
            for (char c : p)
                if (c != WILD && !std::isxdigit((unsigned char)c))
                    fail(std::string("Invalid character '") + c + "' - valid: 0-9, a-f, _ (any)");
            break;
        case Coin::BTC: case Coin::TRX: case Coin::LTC: case Coin::DOGE: case Coin::XMR:
        case Coin::DASH: case Coin::DGB: case Coin::RVN: case Coin::PPC: case Coin::RDD: {
            for (char c : p)
                if (c != WILD && !in(B58, c)) fail(std::string("Invalid Base58 character '") + c + "' - no 0, O, I, l allowed");
            const char first = firstChar(coin);
            if (p[0] != first && p[0] != WILD) {
                if (coin == Coin::BTC) fail("BTC P2PKH addresses always start with '1' - pattern[0] must be '1' or '_'");
                if (coin == Coin::XMR) fail("Monero primary addresses always start with '4' - pattern[0] must be '4' or '_'");
                fail(std::string(coinName(coin)) + " addresses always start with '" + first + "' - pattern[0] must be '" + first + "' or '_'");
            }
            if (coin == Coin::XMR) {
                for (size_t i = 11; i < 77; ++i)
                    if (p[i] != WILD)
                        fail("Monero: only the first 11 and the last 18 characters can be fixed (the start comes from "
                             "the spend key, the end from the view key)");
                if (p[88] != WILD && !in(XMR_POS88, p[88]))
                    fail(std::string("Character '") + p[88] + "' cannot be the 7th character from the end of a Monero "
                         "address. Valid there: 1-9, A-H, J-N, P-V.");
                if (p[77] != WILD && !in(XMR_POS77, p[77]))
                    fail(std::string("Character '") + p[77] + "' cannot be the 18th character from the end of a Monero "
                         "address. Valid there: 1-9, A-H, J-N, P-Z, a-j.");
            }
            if (p[1] != WILD && !in(pos1Set(coin), p[1])) {
                if (coin == Coin::BTC)
                    fail(std::string("Character '") + p[1] + "' cannot appear at position 1 of a BTC P2PKH address. "
                         "Valid chars there are only: 1-9, A-H, J-N, P, Q.");
                if (coin == Coin::XMR)
                    fail(std::string("Character '") + p[1] + "' cannot appear at position 1 of a Monero address. "
                         "Valid chars there are only: 2-9, A, B.");
                fail(std::string("Character '") + p[1] + "' cannot appear at position 1 of a " + coinName(coin) +
                     " address. Valid chars there are only: " + sortedB58(pos1Set(coin)) + ".");
            }
            break;
        }
        case Coin::SOL:
            for (char c : p)
                if (c != WILD && c != FILL && !in(B58, c)) fail(std::string("Invalid Base58 character '") + c + "' - no 0, O, I, l allowed");
            if (p[0] == '1') fail("Solana addresses starting with '1' need a zero first key byte - not supported");
            break;
        case Coin::XLM: case Coin::ALGO:
            for (char c : p)
                if (c != WILD && !in(B32, c)) fail(std::string("Invalid base32 character '") + c + "' - valid: A-Z, 2-7 (no 0, 1, 8, 9); _ = any");
            if (coin == Coin::XLM && p[0] != 'G' && p[0] != WILD) fail("Stellar addresses always start with 'G'");
            if (coin == Coin::XLM && p[1] != WILD && !in("ABCD", p[1])) fail("The second character of a Stellar address can only be A, B, C or D");
            if (coin == Coin::ALGO && p[57] != WILD && (B32.find(p[57]) & 3))
                fail("The last character of an Algorand address can only be A, E, I, M, Q, U, Y or 4");
            break;
        case Coin::EGLD:
            if (p.compare(0, 4, "erd1") != 0) fail("MultiversX patterns must start with erd1");
            for (size_t i = 4; i < p.size(); ++i)
                if (p[i] != WILD && !in(BECH32, p[i])) fail(std::string("Invalid bech32 character '") + p[i] + "' - valid: " + BECH32 + " " + bech32Msg);
            if (p[55] != WILD && p[55] != 'q' && p[55] != 's')
                fail("Character 56 of a MultiversX address can only be q or s (the key's last bit + 4 zero bits)");
            break;
        case Coin::ATOM: {
            const std::string lead = hrp + "1";
            if (p.compare(0, lead.size(), lead) != 0) fail("Cosmos patterns must start with " + lead);
            for (size_t i = lead.size(); i < p.size(); ++i)
                if (p[i] != WILD && !in(BECH32, p[i])) fail(std::string("Invalid bech32 character '") + p[i] + "' - valid: " + BECH32 + " " + bech32Msg);
            break;
        }
        case Coin::ONION:
            for (size_t i = 0; i < p.size(); ++i) {
                const char c = p[i];
                if (c == WILD) continue;
                if (!in("abcdefghijklmnopqrstuvwxyz234567", c))
                    fail(std::string("Invalid character '") + c + "' - onion addresses use a-z and 2-7 (no 0, 1, 8, 9); _ = any");
                if (i >= 34) fail("Onion: up to the first 34 characters can be fixed (a prefix search)");
            }
            break;
        case Coin::NPUB:
            if (p.compare(0, 5, "npub1") != 0) fail("npub patterns must start with npub1");
            for (size_t i = 5; i < p.size(); ++i)
                if (p[i] != WILD && !in(BECH32, p[i])) fail(std::string("Invalid bech32 character '") + p[i] + "' - valid: " + BECH32 + " " + bech32Msg);
            if (p[56] != WILD && p[56] != 'q' && p[56] != 's')
                fail("Character 57 of an npub can only be q or s (the key's last bit + 4 zero bits)");
            break;
        case Coin::BC1Q: case Coin::LTC1Q: {
            const std::string lead = segwitLead(coin);
            if (p.compare(0, lead.size(), lead) != 0) fail(lead + " patterns must start with " + lead);
            for (size_t i = lead.size(); i < p.size(); ++i)
                if (p[i] != WILD && !in(BECH32, p[i])) fail(std::string("Invalid bech32 character '") + p[i] + "' - valid: " + BECH32 + " " + bech32Msg);
            break;
        }
    }
}

Prepared prepare(Coin coin, const std::string& userPattern, const std::string& hrp) {
    Prepared r;
    r.text = expand(coin, userPattern, hrp);
    r.notice = canonicalize(coin, r.text);
    validate(coin, r.text, hrp);
    return r;
}

std::string oldWildcardWarning(const std::string& userPattern) {
    if (upper(userPattern).find("XXXX") == std::string::npos) return "";
    return "Warning: the wildcard is _ and X is a normal character: this pattern "
           "asks for literal X's. Did you mean _? (Short patterns are padded with _ "
           "automatically, e.g. -matching 1Moon)";
}

// --------------------------------------------------------------- full-address check
static bool sameCaseless(char a, char b) { return std::tolower((unsigned char)a) == std::tolower((unsigned char)b); }

bool matches(Coin coin, const std::string& p, const std::string& addr) {
    if (coin == Coin::ETH) {                                   // 0x + 40 hex, any case
        if (addr.size() != 42) return false;
        for (size_t i = 0; i < 40; ++i)
            if (p[i] != WILD && !sameCaseless(p[i], addr[2 + i])) return false;
        return true;
    }
    if (coin == Coin::SOL) {                                   // prefix, anything, suffix at the end; any case
        const size_t dot = p.find(FILL);
        const std::string head = p.substr(0, dot), tail = dot == std::string::npos ? "" : p.substr(dot + 1);
        if (addr.size() < head.size() + tail.size()) return false;
        for (size_t i = 0; i < head.size(); ++i)
            if (head[i] != WILD && !sameCaseless(head[i], addr[i])) return false;
        for (size_t i = 0; i < tail.size(); ++i)
            if (tail[i] != WILD && !sameCaseless(tail[i], addr[addr.size() - tail.size() + i])) return false;
        return true;
    }
    if (addr.size() != p.size()) return false;
    const bool caseless = coin == Coin::BTC || isB58v(coin) || coin == Coin::XMR;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] == WILD) continue;
        if (caseless ? !sameCaseless(p[i], addr[i]) : p[i] != addr[i]) return false;
    }
    return true;
}

// --------------------------------------------------------------- odds
static std::string duration(double s) {
    char buf[32];
    if (s < 60)         snprintf(buf, sizeof buf, "%.1fs", s);
    else if (s < 3600)  snprintf(buf, sizeof buf, "%.1fm", s / 60);
    else if (s < 86400) snprintf(buf, sizeof buf, "%.1fh", s / 3600);
    else                snprintf(buf, sizeof buf, "%.1fd", s / 86400);
    return buf;
}

// 1 / match probability of a Base58 pattern: position 0 is fixed, position 1
// has only a few possible chars, and letters match in either case (29 of 58)
// unless their other case isn't Base58 (i, L, o).
static double base58Factor(const std::string& p, const std::string& pos1) {
    const std::string noAltCase = "iLo";
    double diff = 1.0;
    for (size_t i = 0; i < p.size(); ++i) {
        const char c = p[i];
        if (c == WILD || i == 0) continue;
        const bool pair = std::isalpha((unsigned char)c) && !in(noAltCase, c);
        if (i == 1) {
            int forms = in(pos1, c) ? 1 : 0;
            if (pair && in(pos1, swapcase(c))) ++forms;
            diff *= (double)pos1.size() / std::max(1, forms);
            continue;
        }
        diff *= pair ? 29 : 58;
    }
    return diff;
}

static std::string withCommas(double v) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.0f", v);
    std::string s = buf, out;
    int n = 0;
    for (int i = (int)s.size() - 1; i >= 0; --i) {
        out.insert(out.begin(), s[i]);
        if (++n % 3 == 0 && i > 0) out.insert(out.begin(), ',');
    }
    return out;
}

// Monero: the start (chars 0-10) and the end (77-94) odds, 1.0 = nothing fixed.
static void xmrParts(const std::string& p, double& start, double& end) {
    start = base58Factor(p.substr(0, 11), pos1Set(Coin::XMR));
    end = 1.0;
    for (int i = 77; i < 95 && i < (int)p.size(); ++i) {
        const char c = p[i];
        if (c == WILD) continue;
        const bool pair = std::isalpha((unsigned char)c) && !in("iLo", c);
        if (i == 88 || i == 77) {
            const std::string& valid = i == 88 ? XMR_POS88 : XMR_POS77;
            const int forms = (in(valid, c) ? 1 : 0) + (pair && in(valid, swapcase(c)) ? 1 : 0);
            end *= (i == 88 ? XMR_ODDS88 : XMR_ODDS77) / std::max(1, forms);
        } else {
            end *= pair ? 29 : 58;
        }
    }
}

std::string estimate(double keys, double keysPerSecond) {
    if (keys <= 1 || keysPerSecond <= 0) return "any key matches";
    const double t = keys / keysPerSecond;
    return "~" + duration(t) + " average, 50% by " + duration(std::log(2.0) * t) +
           ", 90% by " + duration(std::log(10.0) * t);
}

// 1 / match probability, and how to describe the fixed chars.
static double expectedKeys(Coin coin, const std::string& p, const std::string& hrp, std::string& fixedDisplay) {
    double expected = 1.0;
    char buf[64];
    if (coin == Coin::XMR) {
        double start, end;                                     // two searches: their key counts add up
        xmrParts(p, start, end);
        expected = (start > 1.0 ? start : 0.0) + (end > 1.0 ? end : 0.0);
        snprintf(buf, sizeof buf, "~%.1f effective (case-insensitive)", expected > 1 ? std::log(expected) / std::log(58.0) : 0.0);
        fixedDisplay = buf;
    } else if (coin == Coin::BTC || isB58v(coin)) {
        expected = base58Factor(p, pos1Set(coin));
        snprintf(buf, sizeof buf, "~%.1f effective (case-insensitive)", expected > 1 ? std::log(expected) / std::log(58.0) : 0.0);
        fixedDisplay = buf;
    } else if (coin == Coin::SOL) {
        for (char c : p) {
            if (c == WILD || c == FILL) continue;
            expected *= (std::isalpha((unsigned char)c) && !in("iLo", c)) ? 29 : 58;
        }
        snprintf(buf, sizeof buf, "~%.1f effective (case-insensitive)", std::log(expected) / std::log(58.0));
        fixedDisplay = buf;
    } else if (isSegwit(coin) || coin == Coin::ATOM || coin == Coin::NPUB) {
        int fixed = 0;
        for (size_t i = isSegwit(coin) ? segwitLead(coin).size() : coin == Coin::NPUB ? 5 : hrp.size() + 1; i < p.size(); ++i) if (p[i] != WILD) ++fixed;
        expected = std::pow(32.0, fixed);
        if (coin == Coin::NPUB && p[56] != WILD) expected /= 16.0;   // char 57 has 2 possible values, not 32
        fixedDisplay = std::to_string(fixed);
    } else if (coin == Coin::XLM || coin == Coin::ALGO || coin == Coin::EGLD) {
        const std::string body = coin == Coin::EGLD ? p.substr(4) : p;
        int fixed = 0;
        for (char c : body) if (c != WILD) ++fixed;
        expected = std::pow(32.0, fixed);
        if (coin == Coin::XLM) expected /= (body[0] != WILD ? 32.0 : 1.0) * (body[1] != WILD ? 8.0 : 1.0);
        fixedDisplay = std::to_string(fixed);
    } else if (coin == Coin::ONION) {
        int fixed = 0;
        for (char c : p) if (c != WILD) ++fixed;
        expected = std::pow(32.0, fixed);
        fixedDisplay = std::to_string(fixed);
    } else {                                                   // ETH
        int fixed = 0;
        for (char c : p) if (c != WILD) ++fixed;
        expected = std::pow(16.0, fixed);
        fixedDisplay = std::to_string(fixed);
    }
    return expected;
}

void printOdds(Coin coin, const std::string& p, const std::string& hrp) {
    std::string fixedDisplay;
    const double expected = expectedKeys(coin, p, hrp, fixedDisplay);
    if (coin == Coin::XMR) {
        double start, end;
        xmrParts(p, start, end);
        if (end > 1.0 && start > 1.0)
            std::cout << "  Two searches: the start (spend key) 1 in " << withCommas(start)
                      << ", then the end (view key) 1 in " << withCommas(end) << "; together:" << std::endl;
        else if (end > 1.0)
            std::cout << "  The end is searched with the view key:" << std::endl;
    }
    if (expected <= 1) {
        std::cout << "  Difficulty : any address matches (no fixed chars)" << std::endl;
        return;
    }
    // The times follow once the search runs, at the speed it measures (app.cpp).
    std::cout << "  Fixed chars: " << fixedDisplay << "  ->  1 in " << withCommas(expected) << " addresses match" << std::endl;
}

Odds odds(Coin coin, const std::string& p, const std::string& hrp) {
    Odds o;
    if (coin == Coin::XMR) {
        double start, end;
        xmrParts(p, start, end);
        o.start = start > 1.0 ? start : 0.0;
        o.end = end > 1.0 ? end : 0.0;
    } else {
        std::string unused;
        const double e = expectedKeys(coin, p, hrp, unused);
        o.start = e > 1.0 ? e : 0.0;
    }
    return o;
}

} // namespace pattern
