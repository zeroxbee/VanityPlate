// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// VanityPlate check module: addresses and import lines (see coins.h).
#include "coins.h"
#include <cctype>
#include "secp256k1.h"
#include "encode.h"
#include "ed25519.h"

namespace check {

static const char* COSMOS_CHAINS[] = { "cosmos", "osmo", "juno", "stars", "akash", "celestia" };

static Bytes keyBytes(const U256& priv) {
    Bytes k(32);
    priv.toBytesBE(k.data());
    return k;
}

static Bytes ethAddressBytes(const secp::Point& pub) {         // last 20 bytes of keccak256(x || y)
    const Bytes h = keccak256(secp::uncompressedXY(pub));
    return Bytes(h.begin() + 12, h.end());
}

std::string secpAddress(Coin coin, const U256& priv, const std::string& hrp) {
    return secpAddressOfPub(coin, secp::pubkey(priv), hrp);
}

std::string secpAddressOfPub(Coin coin, const secp::Point& pub, const std::string& hrp) {
    switch (coin) {
        case Coin::ETH:
            return eip55(ethAddressBytes(pub));
        case Coin::TRX: {
            Bytes payload = { 0x41 };
            const Bytes a = ethAddressBytes(pub);
            payload.insert(payload.end(), a.begin(), a.end());
            return base58check(payload);
        }
        case Coin::BC1Q: case Coin::LTC1Q: {
            std::vector<uint8_t> data = { 0 };                 // witness version 0
            const std::vector<uint8_t> prog = to5bit(hash160(secp::compressed(pub)));
            data.insert(data.end(), prog.begin(), prog.end());
            return bech32(coin == Coin::LTC1Q ? "ltc" : "bc", data);
        }
        case Coin::ATOM:
            return bech32(hrp, to5bit(hash160(secp::compressed(pub))));
        case Coin::NPUB: {                                     // NIP-19: bech32 of the x-only key (BIP340)
            const Bytes c = secp::compressed(pub);
            return bech32("npub", to5bit(Bytes(c.begin() + 1, c.end())));
        }
        default: {                                             // BTC, LTC, DOGE and the other clones
            // The address bytes written out again here on purpose (not types.h's
            // b58vParams): this module checks the search's results independently.
            uint8_t version = 0x00;                            // BTC
            switch (coin) {
                case Coin::LTC:  version = 0x30; break;
                case Coin::DOGE: version = 0x1E; break;
                case Coin::DASH: version = 0x4C; break;
                case Coin::DGB:  version = 0x1E; break;        // = Dogecoin's
                case Coin::RVN:  version = 0x3C; break;
                case Coin::PPC:  version = 0x37; break;
                case Coin::RDD:  version = 0x3D; break;
                default: break;
            }
            Bytes payload = { version };
            const Bytes h = hash160(secp::compressed(pub));
            payload.insert(payload.end(), h.begin(), h.end());
            return base58check(payload);
        }
    }
}

std::vector<std::string> secpKeyLines(Coin coin, const U256& priv, const std::string& hrp,
                                      const std::string& pattern) {
    const Bytes key = keyBytes(priv);
    std::vector<std::string> lines;
    switch (coin) {
        case Coin::BTC:
            lines.push_back("WIF              : " + wif(0x80, key));
            lines.push_back("  (Electrum, Sparrow, Bitcoin Core: import / sweep a private key)");
            break;
        case Coin::BC1Q:
            lines.push_back("WIF              : " + wif(0x80, key));
            lines.push_back("Electrum import  : p2wpkh:" + wif(0x80, key));
            lines.push_back("  (Electrum: import the p2wpkh: line; Sparrow / Bitcoin Core: the WIF as wpkh(...))");
            break;
        case Coin::LTC:
            lines.push_back("WIF              : " + wif(0xB0, key));
            lines.push_back("  (Litecoin Core, Electrum-LTC: import a private key)");
            break;
        case Coin::DOGE:
            lines.push_back("WIF              : " + wif(0x9E, key));
            lines.push_back("  (Dogecoin Core: importprivkey)");
            break;
        case Coin::LTC1Q:
            lines.push_back("WIF              : " + wif(0xB0, key));
            lines.push_back("Electrum import  : p2wpkh:" + wif(0xB0, key));
            lines.push_back("  (Electrum-LTC: import the p2wpkh: line; Litecoin Core: the WIF as wpkh(...))");
            break;
        case Coin::DASH:
            lines.push_back("WIF              : " + wif(0xCC, key));
            lines.push_back("  (Dash Core: Window > Console, importprivkey <WIF>)");
            break;
        case Coin::DGB:
            lines.push_back("WIF              : " + wif(0x80, key));
            lines.push_back("  (DigiByte Core: Window > Console, importprivkey <WIF>)");
            lines.push_back("  Note: DigiByte's WIF byte is Bitcoin's (0x80), and its D... addresses use");
            lines.push_back("  Dogecoin's version byte: import this WIF into a DigiByte wallet, not Dogecoin's.");
            break;
        case Coin::RVN:
            lines.push_back("WIF              : " + wif(0x80, key));
            lines.push_back("  (Raven Core: Window > Console, importprivkey <WIF>)");
            break;
        case Coin::PPC:
            lines.push_back("WIF              : " + wif(0xB7, key));
            lines.push_back("  (Peercoin wallet: Window > Console, importprivkey <WIF>)");
            break;
        case Coin::RDD:
            lines.push_back("WIF              : " + wif(0xBD, key));
            lines.push_back("  (Reddcoin Core: Window > Console, importprivkey <WIF>)");
            break;
        case Coin::ETH:
            lines.push_back("  (MetaMask and most EVM wallets: Import account > private key)");
            break;
        case Coin::TRX:
            lines.push_back("  (TronLink: Import wallet > private key)");
            break;
        case Coin::NPUB: {
            const Bytes c = secp::compressed(secp::pubkey(priv));
            lines.push_back("nsec             : " + bech32("nsec", to5bit(key)));
            lines.push_back("Private key (hex): " + priv.hex());
            lines.push_back("Public key (hex) : " + toHex(Bytes(c.begin() + 1, c.end())));
            lines.push_back("  (Nostr clients: log in with the nsec. Anyone with it can post as you: keep it secret.)");
            break;
        }
        case Coin::ATOM: {
            const secp::Point pub = secp::pubkey(priv);
            const Bytes h = hash160(secp::compressed(pub));
            lines.push_back("Private key (hex): " + priv.hex());
            lines.push_back("  (Keplr: Import an existing wallet > Use recovery phrase or private key > Private key)");
            lines.push_back("Same key on other Cosmos chains (the 32 chars after the prefix carry over;");
            lines.push_back("the last 6 are a checksum that differs per chain):");
            for (const char* chain : COSMOS_CHAINS)
                if (hrp != chain) lines.push_back(std::string("  ") + bech32(chain, to5bit(h)));
            bool fixesChecksum = false;
            for (size_t i = pattern.size() >= 6 ? pattern.size() - 6 : 0; i < pattern.size(); ++i)
                if (pattern[i] != '_') fixesChecksum = true;
            if (fixesChecksum) {
                lines.push_back("  Note: your pattern fixes checksum characters (the last 6), so it holds on " + hrp + "1... only.");
                lines.push_back("  For another chain, search it directly: -coin atom -hrp <chain>.");
            }
            break;
        }
        default:
            break;
    }
    return lines;
}

// ---------------------------------------------------------------- Monero
static std::string leHex(const U256& v) {
    Bytes b(32);
    v.toBytesLE(b.data());
    return toHex(b);
}

static std::string xmrAddressOf(const Bytes& S, const Bytes& V) {
    Bytes data = { 0x12 };                                          // mainnet primary address
    data.insert(data.end(), S.begin(), S.end());
    data.insert(data.end(), V.begin(), V.end());
    const Bytes h = keccak256(data);
    data.insert(data.end(), h.begin(), h.begin() + 4);
    return moneroBase58(data);
}

std::string xmrAddress(const U256& spend) {
    const ed::MoneroKeys k = ed::moneroKeys(spend);
    return xmrAddressOf(k.S, k.V);
}

std::vector<std::string> xmrKeyLines(const U256& spend) {
    const ed::MoneroKeys k = ed::moneroKeys(spend);
    return { "Secret spend key : " + leHex(k.spend),
             "Secret view key  : " + leHex(k.view),
             "  (restore with your wallet's 'restore from keys': address + spend key + view key)" };
}

std::string xmrAddressOfKeys(const Bytes& S32, const Bytes& V32) { return xmrAddressOf(S32, V32); }

std::string xmrAddress(const U256& spend, const U256& view) {
    return xmrAddressOf(ed::encode(ed::mul(modm(spend, ed::L()), ed::base())),
                        ed::encode(ed::mul(modm(view, ed::L()), ed::base())));
}

std::vector<std::string> xmrKeyLines(const U256& spend, const U256& view) {
    return { "Secret spend key : " + leHex(modm(spend, ed::L())),
             "Secret view key  : " + leHex(modm(view, ed::L())),
             "  (restore with your wallet's 'restore from keys': address + spend key + view key;",
             "   the view key was searched on its own, so there is no 25-word seed for this address)" };
}

std::string xmrPrefixOfS(const Bytes& S32) {
    Bytes first = { 0x12 };
    first.insert(first.end(), S32.begin(), S32.begin() + 7);
    return moneroBase58(first);
}

// ---------------------------------------------------------------- seed coins
static std::string seedAddressOfPub(Coin coin, const Bytes& pub) {
    switch (coin) {
        case Coin::SOL:  return base58(pub);
        case Coin::XLM:  return strkey(6 << 3, pub);                // 'G...': account id
        case Coin::ALGO: {
            Bytes d = pub;
            const Bytes h = sha512_256(pub);
            d.insert(d.end(), h.end() - 4, h.end());
            return base32(d);
        }
        default:         return bech32("erd", to5bit(pub));         // EGLD
    }
}

std::string seedAddress(Coin coin, const Bytes& seed32) {
    return seedAddressOfPub(coin, ed::seedPublicKey(seed32));
}

// Algorand mnemonic: the seed as 11-bit words, least significant bits first,
// then a checksum word from the first 11 bits of SHA-512/256(seed).
static std::vector<int> to11bit(const Bytes& data) {
    std::vector<int> out;
    uint32_t acc = 0;
    int bits = 0;
    for (uint8_t b : data) {
        acc |= (uint32_t)b << bits;
        bits += 8;
        if (bits >= 11) { out.push_back(acc & 2047); acc >>= 11; bits -= 11; }
    }
    if (bits) out.push_back(acc & 2047);
    return out;
}

std::vector<std::string> seedKeyLines(Coin coin, const Bytes& seed) {
    const Bytes pub = ed::seedPublicKey(seed);
    const std::string addr = seedAddressOfPub(coin, pub);
    Bytes both = seed;
    both.insert(both.end(), pub.begin(), pub.end());
    switch (coin) {
        case Coin::SOL: {
            std::string json = "[";
            for (size_t i = 0; i < both.size(); ++i) json += (i ? ", " : "") + std::to_string(both[i]);
            json += "]";
            return { "Private key      : " + base58(both),
                     "  (Phantom/Solflare: import private key. solana-keygen keypair file:)",
                     "Keypair JSON     : " + json };
        }
        case Coin::XLM:
            return { "Secret key       : " + strkey(18 << 3, seed),
                     "  (Lobstr, Freighter, Stellar Laboratory: import / sign in with the secret key)" };
        case Coin::ALGO: {
            std::string words;
            for (int w : to11bit(seed)) words += std::string(BIP39_ENGLISH[w]) + " ";
            const Bytes h = sha512_256(seed);
            words += BIP39_ENGLISH[to11bit(Bytes(h.begin(), h.begin() + 2))[0]];
            return { "Mnemonic (25)    : " + words,
                     "  (Pera, Defly: import / recover an account with these 25 words)" };
        }
        default: {                                                   // EGLD: PEM = base64 of hex(seed || pub)
            const std::string hex = toHex(both);
            const std::string body = base64(Bytes(hex.begin(), hex.end()));
            std::vector<std::string> lines = {
                "PEM file (save the lines between the dashes as e.g. wallet.pem; wallet.multiversx.com: PEM):",
                std::string(64, '-'),
                "-----BEGIN PRIVATE KEY for " + addr + "-----" };
            for (size_t i = 0; i < body.size(); i += 64) lines.push_back(body.substr(i, 64));
            lines.push_back("-----END PRIVATE KEY for " + addr + "-----");
            lines.push_back(std::string(64, '-'));
            return lines;
        }
    }
}

// ---------------------------------------------------------------- Tor onion
bool onionScalarValid(const U256& a) {
    return !a.bit(0) && !a.bit(1) && !a.bit(2) && a.bit(254) && !a.bit(255);
}

Bytes onionPublicKey(const U256& a) {
    return ed::encode(ed::mul(a, ed::base()));
}

std::string onionAddressOfPub(const Bytes& pub32) {
    static const char dot[] = ".onion checksum";
    Bytes in(dot, dot + 15);
    in.insert(in.end(), pub32.begin(), pub32.end());
    in.push_back(0x03);
    const Bytes h = sha3_256(in);
    Bytes d = pub32;
    d.push_back(h[0]); d.push_back(h[1]); d.push_back(0x03);
    std::string s = base32(d);                                       // RFC 4648, upper case
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static Bytes onionHeader(const char* text) {                        // 29 chars + 3 NULs = 32 bytes
    Bytes h(text, text + 29);
    h.resize(32, 0);
    return h;
}

Bytes onionSecretKeyFile(const U256& a, const Bytes& prefix32) {
    Bytes f = onionHeader("== ed25519v1-secret: type0 ==");
    uint8_t b[32];
    a.toBytesLE(b);
    f.insert(f.end(), b, b + 32);
    for (auto& x : b) x = 0;
    f.insert(f.end(), prefix32.begin(), prefix32.end());
    return f;
}

Bytes onionPublicKeyFile(const Bytes& pub32) {
    Bytes f = onionHeader("== ed25519v1-public: type0 ==");
    f.insert(f.end(), pub32.begin(), pub32.end());
    return f;
}

} // namespace check
