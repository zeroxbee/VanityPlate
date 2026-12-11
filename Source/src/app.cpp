// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// VanityPlate frontend (see app.h).
//
// One worker thread per GPU: each has its own Dispatcher, makes its own
// secrets, searches for -hoptime seconds per secret ("hop") and hands exact
// matches (with the secret they belong to) to the main thread. The main thread
// checks every match independently (src/verify/), prints it, logs it, and
// keeps the status line.
#include "app.h"
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include "dispatcher.h"
#include "mode.h"
#include "pattern.h"
#include "keygen.h"
#include "version.h"
#include "verify/bignum.h"
#include "verify/secp256k1.h"
#include "verify/ed25519.h"
#include "verify/coins.h"
#include "verify/encode.h"

using check::U256;

namespace {

const std::string LINE(60, '=');

struct Options {
    std::string coin, matching, hrp = "cosmos", logfile, pubkey, devices;
    int count = 1, hoptime = 120, device = 0;
    uint32_t steps = 0, blockSize = 0;
    bool allgpus = false, usecpu = false, lowcpu = false;
    bool benchmark = false;
    int seconds = 10;                    // -benchmark: measured seconds per test
};

void usage() {
    std::cout <<
        "VanityPlate " VANITY_VERSION ": GPU vanity addresses for 18 address types, Tor onion services and Nostr keys\n"
        "\n"
        "usage: vanityplate -coin <coin> -matching <pattern> [options]\n"
        "\n"
        "  -coin <coin>       btc (legacy 1...), bc1q (SegWit), eth (also every EVM chain), trx (Tron),\n"
        "                     ltc (Litecoin L...), ltc1q (Litecoin SegWit), doge (Dogecoin), dash (Dash),\n"
        "                     dgb (DigiByte), rvn (Ravencoin), ppc (Peercoin), rdd (Reddcoin),\n"
        "                     atom (Cosmos; -hrp for other chains),\n"
        "                     xmr (Monero), sol (Solana), xlm (Stellar), algo (Algorand), egld (MultiversX),\n"
        "                     onion (Tor v3 onion service: writes the key folder Tor reads),\n"
        "                     npub (Nostr public key, npub1...)\n"
        "  -matching <pat>    _ = any character (X is a normal character); short patterns are padded\n"
        "                     with _; one . = the rest is the address end: .dead, 1Moon.dead\n"
        "                     Up to: 40 hex chars (ETH, 0x optional), 34 Base58 chars (BTC, TRX, LTC,\n"
        "                     DOGE, DASH, DGB, RVN, PPC, RDD), 42 bech32 chars (bc1q; bc1q is optional),\n"
        "                     43 (ltc1q; ltc1q is optional), <hrp>1 + 38 (ATOM),\n"
        "                     XMR: the first 11 and the last 18 (4AMoon, .cafe, 4AMoon.cafe; an end\n"
        "                     searches a separate view key), 20 before the . and 10 after (SOL),\n"
        "                     56 (XLM: G, A-D, ...), 58 (ALGO), erd1 + 58 (EGLD; erd1 is optional),\n"
        "                     npub1 + 58 (npub; npub1 is optional)\n"
        "  -hrp <prefix>      atom: the chain's address prefix (default cosmos; osmo, juno, stars,\n"
        "                     akash, celestia, ...). Not for chains with Ethereum-style keys.\n"
        "  -count <n>         number of matches to find (default 1)\n"
        "  -hoptime <s>       seconds before starting over from a fresh random key (default 120)\n"
        "  -logfile <file>    append matches (with their private keys!) to this file\n"
        "  -pubkey <hex>      bring your own public key: the search runs from it and prints the\n"
        "                     offset to add to your secret key. secp256k1 coins: 128 hex x||y,\n"
        "                     130 hex 04||x||y or 66 hex compressed; Monero: the public spend key\n"
        "                     (64 hex). Not for SOL / XLM / ALGO / EGLD.\n"
        "  -device <n>        CUDA device (default 0)    -list-devices   list them\n"
        "  -allgpus           every CUDA device          -devices 0,2    these devices\n"
        "  -usecpu            CPU threads search too     -lowcpu         less CPU while waiting (Linux)\n"
        "  -w <n>             CUDA block size (default per coin)   -steps <n>  launch size (default auto)\n"
        "  -benchmark         the speed of every coin, start and end patterns (-coin: one coin,\n"
        "                     -seconds <n>: per test, default 10; -device / -allgpus as above)\n"
        "  -version, -help\n"
        "\n"
        "Examples:\n"
        "  vanityplate -coin btc -matching 1Moon\n"
        "  vanityplate -coin eth -matching .beef          (ends with beef)\n"
        "  vanityplate -coin bc1q -matching cafe\n"
        "  vanityplate -coin dash -matching XMoon\n"
        "  vanityplate -coin atom -hrp osmo -matching cafe\n"
        "  vanityplate -coin xmr -matching 4AMoon\n"
        "  vanityplate -coin sol -matching Moon.moon      (starts Moon, ends moon)\n"
        "  vanityplate -coin algo -matching MOON.CAFE\n"
        "  vanityplate -coin onion -matching cafe         (cafe....onion)\n"
        "  vanityplate -coin npub -matching cafe.cafe     (npub1cafe...cafe)\n"
        "  vanityplate -benchmark                        (every coin, ~8 minutes)\n"
        "Every option also works with two dashes (--coin). -z <public key> runs the bare search engine.\n"
        "Check any key it prints on your own: python verify.py <coin> <key>\n";
}

// "-x" / "--x" -> "x"
std::string optName(const std::string& a) {
    if (a.size() > 2 && a[0] == '-' && a[1] == '-') return a.substr(2);
    if (a.size() > 1 && a[0] == '-') return a.substr(1);
    return "";
}

int parse(int argc, char* argv[], Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i], n = optName(a);
        auto value = [&](const char* what) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(a + " needs " + what);
            return argv[++i];
        };
        auto number = [&](const char* what) -> int {
            const std::string v = value(what);
            try { return std::stoi(v); } catch (...) { throw std::invalid_argument(a + " needs " + what + ", got '" + v + "'"); }
        };
        if (n == "coin") o.coin = value("a coin");
        else if (n == "matching" || n == "5") o.matching = value("a pattern");
        else if (n == "hrp") o.hrp = value("a prefix");
        else if (n == "count") o.count = number("a number");
        else if (n == "hoptime") o.hoptime = number("seconds");
        else if (n == "logfile") o.logfile = value("a file name");
        else if (n == "pubkey") o.pubkey = value("a public key");
        else if (n == "device" || n == "d") o.device = number("a device number");
        else if (n == "devices") o.devices = value("a list like 0,2");
        else if (n == "w" || n == "work") o.blockSize = (uint32_t)number("a block size");
        else if (n == "steps") o.steps = (uint32_t)number("a number");
        else if (n == "allgpus") o.allgpus = true;
        else if (n == "usecpu" || n == "c") o.usecpu = true;
        else if (n == "lowcpu") o.lowcpu = true;
        else if (n == "benchmark") o.benchmark = true;
        else if (n == "seconds") o.seconds = number("seconds");
        else if (n == "I" || n == "inverse-multiple") value("a number");          // older scripts' option, ignored
        else if (n == "list-devices" || n == "L") return listDevices() == 0 ? 2 : 3;
        else if (n == "version" || n == "v") { std::cout << "vanityplate " VANITY_VERSION << std::endl; return 2; }
        else if (n == "help" || n == "h") { usage(); return 2; }
        else throw std::invalid_argument("unknown option: " + a + " (vanityplate -help lists them)");
    }
    return 0;
}

bool coinFromName(std::string s, Coin& c) {
    for (auto& ch : s) ch = (char)std::tolower((unsigned char)ch);
    static const char* names[kCoinCount] = { "btc", "eth", "bc1q", "ltc", "doge", "trx", "xmr", "sol", "xlm", "algo", "egld",
                                             "atom", "onion", "npub", "dash", "dgb", "rvn", "ppc", "rdd", "ltc1q" };
    for (int i = 0; i < kCoinCount; ++i) if (s == names[i]) { c = (Coin)i; return true; }
    return false;
}

const char* coinTitle(Coin c) {
    switch (c) {
        case Coin::ETH:  return "Ethereum";
        case Coin::BTC:  return "Bitcoin";
        case Coin::TRX:  return "Tron";
        case Coin::LTC:  return "Litecoin (legacy L...)";
        case Coin::DOGE: return "Dogecoin";
        case Coin::BC1Q: return "Bitcoin SegWit (bc1q, P2WPKH)";
        case Coin::ATOM: return "Cosmos (ATOM)";
        case Coin::XMR:  return "Monero (primary address 4...)";
        case Coin::SOL:  return "Solana";
        case Coin::XLM:  return "Stellar";
        case Coin::ALGO: return "Algorand";
        case Coin::EGLD: return "MultiversX (EGLD)";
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

std::string lowerStr(std::string s) { for (auto& ch : s) ch = (char)std::tolower((unsigned char)ch); return s; }

// How long a match took: 12.3s, 4m 12s, 1h 03m 12s, 2d 03h 10m.
std::string elapsedText(double s) {
    char buf[48];
    const long long t = (long long)s;
    if (s < 60)         snprintf(buf, sizeof buf, "%.1fs", s);
    else if (s < 3600)  snprintf(buf, sizeof buf, "%lldm %02llds", t / 60, t % 60);
    else if (s < 86400) snprintf(buf, sizeof buf, "%lldh %02lldm %02llds", t / 3600, t / 60 % 60, t % 60);
    else                snprintf(buf, sizeof buf, "%lldd %02lldh %02lldm", t / 86400, t / 3600 % 24, t / 60 % 60);
    return buf;
}

std::string formatKps(double kps) {
    char buf[32];
    if (kps >= 1e9)      snprintf(buf, sizeof buf, "%.3f Gkey/s", kps / 1e9);
    else if (kps >= 1e6) snprintf(buf, sizeof buf, "%.1f Mkey/s", kps / 1e6);
    else if (kps >= 1e3) snprintf(buf, sizeof buf, "%.1f Kkey/s", kps / 1e3);
    else                 snprintf(buf, sizeof buf, "%.0f key/s", kps);
    return buf;
}

// A fresh secret in [1, m-1] from the system generator: random bits up to m's
// length, retried until below m (uniform; at most a few tries).
U256 newSecretBelow(const U256& m) {
    int top = 255;
    while (top > 0 && !m.bit(top)) --top;
    for (;;) {
        uint8_t b[32];
        secureRandom(b, 32);
        U256 k = U256::fromBytesBE(b);
        wipe(b, sizeof b);
        for (int i = top + 1; i < 256; ++i) k.w[i >> 5] &= ~(1u << (i & 31));
        if (!k.isZero() && check::cmp(k, m) < 0) return k;
    }
}

// A Tor v3 secret scalar a0 from the system generator: clamped (low 3 bits
// clear, bit 254 set, bit 255 clear) and bit 253 clear too, so that a0 + 8k
// stays a valid clamped scalar for every offset k the search can report (< 2^210).
U256 newOnionScalar() {
    uint8_t b[32];
    secureRandom(b, 32);
    b[0] &= 248;
    b[31] = (uint8_t)((b[31] & 31) | 64);
    const U256 a = U256::fromBytesLE(b);
    wipe(b, sizeof b);
    return a;
}

std::string pubHex(const check::secp::Point& p) { return check::toHex(check::secp::uncompressedXY(p)); }

// Tor v3: the folder <address>.onion in the current directory with the three
// files Tor reads. Written under a temporary name and renamed, never over an
// existing folder; owner-only permissions where the OS has them (Tor refuses a
// group- or world-readable key directory on Unix). Returns the folder's full
// path, or "" with `err` set.
std::string writeOnionFolder(const std::string& addr, const U256& a, const check::Bytes& prefix,
                             const check::Bytes& pub, std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir = fs::absolute(fs::path(addr + ".onion"), ec);
    const fs::path tmp = fs::absolute(fs::path("." + addr + ".tmp"), ec);
    if (fs::exists(dir, ec)) { err = dir.string() + " already exists (not overwritten)"; return ""; }
    fs::remove_all(tmp, ec);
    if (!fs::create_directory(tmp, ec)) { err = "can't create " + tmp.string() + ": " + ec.message(); return ""; }
    fs::permissions(tmp, fs::perms::owner_all, fs::perm_options::replace, ec);
    check::Bytes secretFile = check::onionSecretKeyFile(a, prefix);
    const check::Bytes publicFile = check::onionPublicKeyFile(pub);
    const std::string host = addr + ".onion\n";
    auto put = [&](const char* name, const uint8_t* data, size_t n) {
        const fs::path f = tmp / name;
        std::ofstream o(f, std::ios::binary | std::ios::trunc);
        o.write((const char*)data, (std::streamsize)n);
        o.close();
        fs::permissions(f, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace, ec);
        return !o.fail();
    };
    bool good = put("hs_ed25519_secret_key", secretFile.data(), secretFile.size()) &&
                put("hs_ed25519_public_key", publicFile.data(), publicFile.size()) &&
                put("hostname", (const uint8_t*)host.data(), host.size());
    wipe(secretFile.data(), secretFile.size());
    // Read the secret key back and check it gives this address.
    if (good) {
        std::ifstream in(tmp / "hs_ed25519_secret_key", std::ios::binary);
        check::Bytes back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        good = back.size() == 96;
        if (good) {
            const U256 a2 = U256::fromBytesLE(back.data() + 32);
            good = check::onionScalarValid(a2) && check::onionAddressOfPub(check::onionPublicKey(a2)) == addr;
        }
        wipe(back.data(), back.size());
    }
    if (!good) { fs::remove_all(tmp, ec); err = "writing the key files failed"; return ""; }
    fs::rename(tmp, dir, ec);
    if (ec) { err = "can't rename " + tmp.string() + " to " + dir.string() + ": " + ec.message(); return ""; }
    return dir.string();
}

void appendLog(const std::string& file, const std::vector<std::string>& lines) {
    std::ofstream f(file, std::ios::app);
    for (const auto& l : lines) f << l << "\n";
}

// ---------------------------------------------------------------- run state

// What one hop searches from: the secret (secp256k1 / Monero scalar, or the
// seed coins' master seed), its public point, and the key the GPU gets
// (secp256k1 / Monero: affine x || y hex; seed coins: the master seed).
struct Key {
    U256 secret;
    check::Bytes master = check::Bytes(32);
    check::secp::Point pub;
    check::ed::Point S;
    std::string gpuKey;
    // Monero end patterns: the address's spend key (stage 1's result, or the
    // hop's own key), its public key, and the view key search (stage 2).
    U256 spend2, spendOffset, view;    // spendOffset: -pubkey, what the user adds to their secret
    check::Bytes S2;
    std::string gpuView;
    void wipeSecrets() {
        wipe(&secret, sizeof secret); wipe(master.data(), master.size());
        wipe(&spend2, sizeof spend2); wipe(&view, sizeof view);
    }
};

// One exact match from a worker, with the key it belongs to.
struct Hit {
    int device = 0, hop = 0;
    Found found{};
    Key key;
};

struct Worker {
    int device = 0;
    std::thread thread;
    std::mutex mu;                       // guards d (the main thread reads its speed)
    Dispatcher* d = nullptr;
    Dispatcher* dStart = nullptr;        // Monero end patterns: both stages (their speeds differ)
    Dispatcher* dEnd = nullptr;
    std::atomic<int> hops{0};
    std::atomic<bool> ready{false};      // prepared, searching
    std::atomic<bool> done{false};
    std::string error;                   // set before done, if it failed
};

struct Run {
    Coin coin;
    Options o;
    pattern::Prepared pat;
    Mode mode;
    uint32_t blockSize = 0;
    bool xmr = false, seedCoin = false, byopk = false, single = true;
    bool onion = false;                      // Tor v3: secret = clamped scalar (Key::secret) + prefix (Key::master)
    bool xmrEnd = false, xmrStart = false;   // Monero end pattern; and a start beyond the '4' too
    Mode modeStart, modeEnd;                 // ... split into the two searches
    check::secp::Point userPub;
    check::ed::Point userS;

    std::atomic<bool> stop{false};
    std::mutex mu;                       // the hit queue
    std::condition_variable cv;
    std::deque<Hit> hits;
    bool busy = false;                   // the main thread is checking a batch (guarded by mu)
    std::mutex printMu;                  // one writer at a time on the console
    std::vector<std::unique_ptr<Worker>> workers;
};

// Ctrl+C: stop every dispatcher (fixed table: no locks in a signal handler).
std::atomic<bool> g_abort{false};
Dispatcher* volatile g_dispatchers[64] = {};

void onSignal(int) {
    g_abort = true;
    for (auto* d : g_dispatchers) if (d) d->requestQuit();
}

void registerDispatcher(int slot, Dispatcher* d) {
    if (slot >= 0 && slot < 64) g_dispatchers[slot] = d;
}

void newKey(const Run& r, Key& k) {
    if (r.seedCoin) {
        secureRandom(k.master.data(), k.master.size());
        k.gpuKey = check::toHex(k.master);
    } else if (r.onion) {
        k.secret = newOnionScalar();
        secureRandom(k.master.data(), k.master.size());          // the expanded key's prefix (signing nonces)
        U256 x, y;
        check::ed::affine(check::ed::mul(k.secret, check::ed::base()), x, y);
        k.gpuKey = x.hex() + y.hex();
    } else if (r.xmr) {
        if (!r.byopk) { k.secret = newSecretBelow(check::ed::L()); k.S = check::ed::mul(k.secret, check::ed::base()); }
        else          k.S = r.userS;
        U256 x, y;
        check::ed::affine(k.S, x, y);
        k.gpuKey = x.hex() + y.hex();
    } else {
        if (!r.byopk) { k.secret = newSecretBelow(check::secp::N()); k.pub = check::secp::pubkey(k.secret); }
        else          k.pub = r.userPub;
        k.gpuKey = pubHex(k.pub);
    }
}

void clearStatus() { std::cerr << "\33[2K\r" << std::flush; }

// Monero end patterns: a fresh view secret and its point for the GPU.
void newView(Key& k) {
    k.view = newSecretBelow(check::ed::L());
    U256 x, y;
    check::ed::affine(check::ed::mul(k.view, check::ed::base()), x, y);
    k.gpuView = x.hex() + y.hex();
}

std::string shortKey(const std::string& k) { return k.substr(0, 16) + "..." + k.substr(k.size() - 8); }

// Monero end patterns, one GPU: stage 1 finds the start with the spend key
// (skipped when only the '4' is fixed), stage 2 the end with a view key
// searched on its own; each stage has its own dispatcher (they don't share GPU
// constants) and hops to a new key after -hoptime. Then the next match starts
// over with a new spend key.
void runWorkerXmrEnd(Run& r, Worker& w, int slot) {
    std::unique_ptr<Dispatcher> dS, dE;                  // outlive the try: w never points at a freed one
    auto use = [&](Dispatcher* d) {
        {
            std::lock_guard<std::mutex> lk(w.mu);
            w.d = d;
            if (!d) { w.dStart = nullptr; w.dEnd = nullptr; }
        }
        registerDispatcher(slot, d);
        if (g_abort && d) d->requestQuit();
    };
    auto say = [&](const std::string& line) {
        if (!r.single) return;
        std::lock_guard<std::mutex> lk(r.printMu);
        clearStatus();
        std::cout << line << std::endl;
    };
    Key key;
    try {
        newKey(r, key);
        newView(key);
        {
            std::lock_guard<std::mutex> lk(r.printMu);
            clearStatus();
            if (!bindDevice(w.device, r.o.lowcpu)) throw std::runtime_error("GPU" + std::to_string(w.device) + " not usable");
            if (r.xmrStart) {
                dS = std::make_unique<Dispatcher>(r.coin, r.modeStart, r.o.steps, r.blockSize, key.gpuKey, false, w.device);
                dS->setQuiet(true);
            }
            dE = std::make_unique<Dispatcher>(r.coin, r.modeEnd, r.o.steps, r.blockSize, key.gpuView, false, w.device);
            dE->setQuiet(true);
            const check::Bytes S0 = check::ed::encode(key.S);
            dE->setXmrSpend(S0.data());
            std::lock_guard<std::mutex> lw(w.mu);
            w.dStart = dS.get();
            w.dEnd = dE.get();
        }
        Found foundS{}, foundE{};                          // one per stage: both may report while tuning
        if (dS) dS->setFoundHandler([&](const Found& f) { foundS = f; });
        dE->setFoundHandler([&](const Found& f) { foundE = f; });
        {
            std::lock_guard<std::mutex> lk(r.printMu);
            clearStatus();
            if (dS) { std::cout << "Start (spend key) search:" << std::endl; dS->prepare(); }
            std::cout << "End (view key) search:" << std::endl;
            dE->prepare();
        }
        w.ready = true;
        int hop = 0;
        bool firstKey = true;
        const std::string secs = std::to_string(r.o.hoptime) + "s";
        while (!r.stop && !g_abort) {
            // Stage 1: the start (spend key). The first search uses the key the
            // dispatcher was prepared with; every later one a new key.
            if (!firstKey) { key.wipeSecrets(); newKey(r, key); }
            key.spendOffset = U256::fromU64(0);
            if (dS) {
                use(dS.get());
                bool hit = false;
                for (bool first = true; !hit && !r.stop && !g_abort && !dS->quitRequested(); first = false) {
                    w.hops = ++hop;
                    if (!first) { key.wipeSecrets(); newKey(r, key); }
                    if (!firstKey || !first) dS->reseed(key.gpuKey);
                    firstKey = false;
                    say("\n[Hop " + std::to_string(hop) + "] Start: " + (r.byopk ? "your public spend key " : "new spend public key: ") +
                        shortKey(key.gpuKey));
                    hit = dS->search(r.o.hoptime);
                    if (!hit && !r.stop && !g_abort && !dS->quitRequested())
                        say("[Hop " + std::to_string(hop) + "] No start match in " + secs + ", hopping to a new spend key...");
                }
                if (!hit) break;
                U256 off;
                for (int i = 0; i < 4; ++i) { off.w[2 * i] = (uint32_t)foundS.offset[i]; off.w[2 * i + 1] = (uint32_t)(foundS.offset[i] >> 32); }
                if (r.byopk) {
                    key.spendOffset = off;
                    key.S2 = check::ed::encode(check::ed::add(key.S, check::ed::mul(check::modm(off, check::ed::L()), check::ed::base())));
                } else {
                    key.spend2 = check::addmod(key.secret, off, check::ed::L());
                    key.S2 = check::ed::encode(check::ed::mul(key.spend2, check::ed::base()));
                }
                say("[Hop " + std::to_string(hop) + "] Start found: " + foundS.shown + "..., now the end (view key)");
            } else {
                firstKey = false;
                if (!r.byopk) key.spend2 = key.secret;
                key.S2 = check::ed::encode(key.S);
            }
            // Stage 2: the end (view key), for this spend key. Always from a
            // new view key: reseed also clears what an earlier spend key found.
            dE->setXmrSpend(key.S2.data());
            use(dE.get());
            bool hit = false;
            while (!hit && !r.stop && !g_abort && !dE->quitRequested()) {
                w.hops = ++hop;
                newView(key);
                dE->reseed(key.gpuView);
                say("[Hop " + std::to_string(hop) + "] End: new view public key: " + shortKey(key.gpuView));
                hit = dE->search(r.o.hoptime);
                if (!hit && !r.stop && !g_abort && !dE->quitRequested())
                    say("[Hop " + std::to_string(hop) + "] No end match in " + secs + ", hopping to a new view key...");
            }
            if (!hit) break;
            Hit h;
            h.device = w.device; h.hop = hop; h.found = foundE; h.key = key;
            { std::lock_guard<std::mutex> lk(r.mu); r.hits.push_back(std::move(h)); }
            r.cv.notify_all();
            if (r.single) {
                std::unique_lock<std::mutex> lk(r.mu);
                r.cv.wait(lk, [&] { return (r.hits.empty() && !r.busy) || r.stop || g_abort; });
            }
        }
        use(nullptr);
    } catch (const std::exception& e) {
        use(nullptr);
        w.error = e.what();
    }
    key.wipeSecrets();
    w.done = true;
    r.cv.notify_all();
}

void runWorker(Run& r, Worker& w, int slot) {
    if (r.xmrEnd) { runWorkerXmrEnd(r, w, slot); return; }
    try {
        Key key;
        newKey(r, key);
        std::unique_ptr<Dispatcher> d;
        {
            std::lock_guard<std::mutex> lk(r.printMu);         // setup output in one piece per GPU
            clearStatus();
            if (!bindDevice(w.device, r.o.lowcpu)) throw std::runtime_error("GPU" + std::to_string(w.device) + " not usable");
            d = std::make_unique<Dispatcher>(r.coin, r.mode, r.o.steps, r.blockSize, key.gpuKey, r.o.usecpu, w.device);
            d->setQuiet(true);
        }
        Found found{};
        d->setFoundHandler([&](const Found& f) { found = f; });
        { std::lock_guard<std::mutex> lk(w.mu); w.d = d.get(); }
        registerDispatcher(slot, d.get());
        if (g_abort) d->requestQuit();
        {
            std::lock_guard<std::mutex> lk(r.printMu);
            clearStatus();
            d->prepare();
        }
        w.ready = true;
        for (int hop = 1; !r.stop && !d->quitRequested(); ++hop) {
            if (hop > 1) {
                key.wipeSecrets();
                newKey(r, key);
                std::lock_guard<std::mutex> lk(r.printMu);       // -usecpu: the CPU worker restarts and says so
                if (r.o.usecpu) clearStatus();
                d->reseed(key.gpuKey);
            }
            w.hops = hop;
            if (r.single) {
                std::lock_guard<std::mutex> lk(r.printMu);
                clearStatus();
                std::cout << "\n[Hop " << hop << "] ";
                if (r.seedCoin) std::cout << "New random master seed (secret, not shown)" << std::endl;
                else std::cout << (r.byopk ? "Your public key " : "New seed public key: ")
                               << key.gpuKey.substr(0, 16) << "..." << key.gpuKey.substr(key.gpuKey.size() - 8) << std::endl;
            }
            const bool hit = d->search(r.o.hoptime);
            if (r.stop || d->quitRequested()) break;
            if (hit) {
                Hit h;
                h.device = w.device; h.hop = hop; h.found = found; h.key = key;
                { std::lock_guard<std::mutex> lk(r.mu); r.hits.push_back(std::move(h)); }
                r.cv.notify_all();
                if (r.single) {                              // one GPU: let the match be shown first, in order
                    std::unique_lock<std::mutex> lk(r.mu);
                    r.cv.wait(lk, [&] { return (r.hits.empty() && !r.busy) || r.stop || g_abort; });
                }
            } else if (r.single) {
                std::lock_guard<std::mutex> lk(r.printMu);
                clearStatus();
                std::cout << "[Hop " << hop << "] No exact match in " << r.o.hoptime << "s, hopping to new seed..." << std::endl;
            }
        }
        registerDispatcher(slot, nullptr);
        { std::lock_guard<std::mutex> lk(w.mu); w.d = nullptr; }
        key.wipeSecrets();
    } catch (const std::exception& e) {
        registerDispatcher(slot, nullptr);
        { std::lock_guard<std::mutex> lk(w.mu); w.d = nullptr; }
        w.error = e.what();
    }
    w.done = true;
    r.cv.notify_all();
}

// The status line: one GPU like the engine prints it, several with hop counts.
void printStatus(Run& r) {
    bool any = false;
    for (auto& w : r.workers) any = any || w->ready;
    if (!any) return;
    double total = 0;
    int hops = 0;
    std::string parts;
    for (auto& w : r.workers) {
        double s = 0;
        { std::lock_guard<std::mutex> lk(w->mu); if (w->d) s = w->d->speed(); }
        total += s;
        hops += w->hops;
        parts += "GPU" + std::to_string(w->device) + ": " + formatKps(s) + (r.single ? "" : " | ");
    }
    std::lock_guard<std::mutex> lk(r.printMu);
    if (r.single) std::cerr << "\33[2K\r  Total: " << formatKps(total) << " - " << parts << std::flush;
    else          std::cerr << "\33[2K\r[Hops: " << hops << "] " << parts << "Total: " << formatKps(total) << std::flush;
}

// Check one match independently and build its output block. Returns false for
// a match that isn't one (near miss) or doesn't verify; `counted` says which.
bool processHit(Run& r, Hit& h, int matchNo, std::vector<std::string>& block, bool& nearMiss) {
    const Coin coin = r.coin;
    const Found& found = h.found;
    nearMiss = false;
    // The full-address check: seed coins report only the prefix they scored, so
    // derive the real address from the seed first; the others show the whole
    // address (secp256k1) or the scored prefix (Monero), and some end
    // characters are judged by an estimate on the GPU.
    check::Bytes seed;
    std::string derived;
    if (r.seedCoin) {
        seed = h.key.master;                                     // seed = master[0..23] || (master[24..31] + index)
        uint64_t lo = 0;
        for (int i = 24; i < 32; ++i) lo = (lo << 8) | seed[i];
        lo += found.index;
        for (int i = 31; i >= 24; --i) { seed[i] = (uint8_t)lo; lo >>= 8; }
        derived = check::seedAddress(coin, seed);
    }
    if (!r.xmr && !r.onion && coin != Coin::NPUB && !pattern::matches(coin, r.pat.text, r.seedCoin ? derived : found.shown)) {
        nearMiss = true;
        block = { "Near miss " + (r.seedCoin ? derived : found.shown) + " (the end chars differ), hopping..." };
        wipe(seed.data(), seed.size());
        return false;
    }

    U256 offset;
    for (int i = 0; i < 4; ++i) { offset.w[2 * i] = (uint32_t)found.offset[i]; offset.w[2 * i + 1] = (uint32_t)(found.offset[i] >> 32); }
    const std::string where = r.single ? "on hop " + std::to_string(h.hop)
                                       : "on GPU" + std::to_string(h.device) + " (hop " + std::to_string(h.hop) + " on that GPU)";
    const std::string head = "[" + std::string(coinLabel(coin)) + "] EXACT MATCH #" + std::to_string(matchNo) +
                             " of " + std::to_string(r.o.count) + " found " + where + "!";
    const std::string verdict = "Verification     : ";
    bool ok;
    if (r.seedCoin) {
        // The search reported a prefix; the address derived from the seed must start with it.
        ok = derived.compare(0, found.shown.size(), found.shown) == 0;
        block = { LINE, head, LINE,
                  "Address          : " + found.shown + "...  (the part the search scored)",
                  "Final private key: " + check::toHex(seed) + "  (the 32-byte seed)",
                  "Verified address : " + derived,
                  verdict + (ok ? "OK" : "MISMATCH - something went wrong!") };
        for (const auto& l : check::seedKeyLines(coin, seed)) block.push_back(l);
        block.push_back(LINE);
        wipe(seed.data(), seed.size());
    } else if (r.xmrEnd) {
        // The view key the search found; the spend key came from stage 1 (or the hop).
        const U256 view2 = check::addmod(h.key.view, offset, check::ed::L());
        const check::Bytes V2 = check::ed::encode(check::ed::mul(view2, check::ed::base()));
        const std::string addr = check::xmrAddressOfKeys(h.key.S2, V2);
        const std::string end = found.shown.size() > 3 ? found.shown.substr(3) : "";
        ok = addr.size() == 95 && end.size() == 18 && addr.compare(95 - 18, 18, end) == 0 &&
             pattern::matches(coin, r.pat.text, addr);
        if (r.byopk) {
            uint8_t vb[32];
            view2.toBytesLE(vb);
            const std::string viewHex = check::toHex(check::Bytes(vb, vb + 32));
            wipe(vb, sizeof vb);
            block = { LINE, head, LINE,
                      "Address          : " + addr,
                      verdict + (ok ? "OK" : "MISMATCH - something went wrong!") +
                          "  (from your public spend key" + (r.xmrStart ? " + offset" : "") + " and the view key below)",
                      "Spend key offset : " + h.key.spendOffset.hex() + (r.xmrStart ? "" : "  (none: your spend key as is)"),
                      "Secret view key  : " + viewHex + "  (made here: it shows incoming funds, it can't spend)",
                      "Your secret spend key for this address: run this where it is (it never needs to come here):",
                      "  python verify.py combine xmr <your secret spend key> " + h.key.spendOffset.hex() + " -view " + viewHex,
                      "  (then 'restore from keys' in your wallet: address + spend key + view key; no 25-word seed)",
                      LINE };
        } else {
            block = { LINE, head, LINE,
                      "Address (end)    : " + found.shown,
                      "Verified address : " + addr,
                      verdict + (ok ? "OK" : "MISMATCH - something went wrong!") };
            for (const auto& l : check::xmrKeyLines(h.key.spend2, view2)) block.push_back(l);
            block.push_back(LINE);
        }
    } else if (r.onion) {
        // a = a0 + 8 * offset (no reduction: Tor stores the scalar as is), then everything again from a.
        U256 off8 = offset, a;
        add(off8, off8, off8); add(off8, off8, off8); add(off8, off8, off8);
        const bool carry = add(a, h.key.secret, off8) != 0;
        const check::Bytes pub = check::onionPublicKey(a);
        const std::string addr = check::onionAddressOfPub(pub);
        ok = !carry && check::onionScalarValid(a) && addr.compare(0, found.shown.size(), found.shown) == 0 &&
             pattern::matches(coin, r.pat.text, addr);
        std::string folder, err;
        if (ok) folder = writeOnionFolder(addr, a, h.key.master, pub, err);
        wipe(&a, sizeof a);
        block = { LINE, head, LINE,
                  "Address (start)  : " + found.shown + "...",
                  "Verified address : " + addr + ".onion",
                  verdict + (ok ? "OK" : "MISMATCH - something went wrong!") };
        if (ok && !folder.empty()) {
            block.push_back("Key folder       : " + folder);
            block.push_back("  (hs_ed25519_secret_key, hs_ed25519_public_key, hostname: copy them into your");
            block.push_back("   HiddenServiceDir; Tor only needs hs_ed25519_secret_key. Keep that file secret.)");
        } else if (ok) {
            block.push_back("Key folder       : NOT WRITTEN - " + err);
            ok = false;
        }
        block.push_back(LINE);
    } else if (r.xmr && r.byopk) {
        // No secret here: the first 11 chars depend on the spend point only.
        const check::ed::Point S2 = check::ed::add(h.key.S, check::ed::mul(check::modm(offset, check::ed::L()), check::ed::base()));
        const std::string prefix = check::xmrPrefixOfS(check::ed::encode(S2));
        ok = prefix == found.shown;
        block = { LINE, head, LINE,
                  "Address (start)  : " + found.shown,
                  "Offset           : " + offset.hex(),
                  "Verified start   : " + prefix + "  (from your public spend key + offset)",
                  verdict + (ok ? "OK" : "MISMATCH - something went wrong!"),
                  "Your keys and the full address (the rest depends on your view key): run this where your",
                  "secret spend key is (it never needs to come here):",
                  "  python verify.py combine xmr <your secret spend key> " + offset.hex(),
                  LINE };
    } else if (r.xmr) {
        const U256 key = check::addmod(h.key.secret, offset, check::ed::L());
        const std::string addr = check::xmrAddress(key);
        ok = addr.compare(0, 11, found.shown) == 0 && pattern::matches(coin, r.pat.text, addr);
        block = { LINE, head, LINE,
                  "Address (start)  : " + found.shown,
                  "Verified address : " + addr,
                  verdict + (ok ? "OK" : "MISMATCH - something went wrong!") };
        for (const auto& l : check::xmrKeyLines(key)) block.push_back(l);
        block.push_back(LINE);
    } else if (r.byopk) {
        // No secret here: check the public point the offset leads to instead.
        const check::secp::Point q = check::secp::combinePublic(h.key.pub, offset, found.variant);
        const std::string verified = check::secpAddressOfPub(coin, q, r.o.hrp);
        ok = coin == Coin::ETH  ? lowerStr(verified) == lowerStr(found.shown)
           : coin == Coin::NPUB ? verified.compare(0, found.shown.size(), found.shown) == 0 && pattern::matches(coin, r.pat.text, verified)
           :                      verified == found.shown;
        block = { LINE, head, LINE,
                  coin == Coin::NPUB ? "Address (start)  : " + found.shown + "..." : "Address          : " + found.shown,
                  "Offset           : " + offset.hex(),
                  "Verified address : " + verified + "  (from your public key + offset)",
                  verdict + (ok ? "OK" : "MISMATCH - something went wrong!"),
                  "Your private key: run this where your secret key is (it never needs to come here):",
                  "  python verify.py combine " + lowerStr(r.o.coin) + " <your secret hex> " + offset.hex() + " " + std::to_string(found.variant),
                  LINE };
    } else {
        const U256 key = check::secp::combine(h.key.secret, offset, found.variant);
        const std::string verified = check::secpAddress(coin, key, r.o.hrp);
        ok = (coin == Coin::ETH  ? lowerStr(verified) == lowerStr(found.shown)
            : coin == Coin::NPUB ? verified.compare(0, found.shown.size(), found.shown) == 0
            :                      verified == found.shown)
             && pattern::matches(coin, r.pat.text, verified);
        block = { LINE, head, LINE,
                  coin == Coin::NPUB ? "Address (start)  : " + found.shown + "..." : "Address          : " + found.shown,
                  "Final private key: " + key.hex(),
                  "Verified address : " + verified,
                  verdict + (ok ? "OK" : "MISMATCH - something went wrong!") };
        for (const auto& l : check::secpKeyLines(coin, key, r.o.hrp, r.pat.text)) block.push_back(l);
        block.push_back(LINE);
    }
    return ok;
}

// The CUDA devices to use: -allgpus, -devices 0,2, or -device n.
bool pickDevices(const Options& o, std::vector<int>& out) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::cerr << "Error: no CUDA devices found" << std::endl;
        return false;
    }
    if (o.allgpus) {
        for (int i = 0; i < n; ++i) out.push_back(i);
    } else if (!o.devices.empty()) {
        std::stringstream ss(o.devices);
        std::string item;
        while (std::getline(ss, item, ',')) {
            try { out.push_back(std::stoi(item)); }
            catch (...) { std::cerr << "Error: -devices takes a list like 0,2" << std::endl; return false; }
        }
    } else {
        out.push_back(o.device);
    }
    for (int d : out)
        if (d < 0 || d >= n) {
            std::cerr << "Error: device " << d << " out of range (have " << n << " device(s), valid IDs 0.."
                      << n - 1 << "); -list-devices shows them" << std::endl;
            return false;
        }
    if (out.empty() || out.size() > 64) { std::cerr << "Error: 1 to 64 devices" << std::endl; return false; }
    return true;
}

// ---------------------------------------------------------------- -benchmark

// One row per coin: a start pattern, and an end pattern where the end has a
// search path of its own (checksum chars: Base58Check, bech32, the seed coins'
// end kernel; Monero: the view key search). ETH's end costs what its start does.
// Long enough to practically never match (odds 1e14+); a match is skipped anyway.
// The Bitcoin clones run LTC's kernels (ltc1q bc1q's) but get rows of their own:
// users look for their coin in the table.
struct BenchCase { Coin coin; const char* start; const char* end; };
const BenchCase BENCH[] = {
    { Coin::BTC,  "1MoonMoon",    ".MoonMoon" },
    { Coin::BC1Q, "cafecafeca",   ".cafecafeca" },
    { Coin::ETH,  "deadbeefcafe", nullptr },
    { Coin::TRX,  "TMoonMoon",    ".MoonMoon" },
    { Coin::LTC,  "LMoonMoon",    ".MoonMoon" },
    { Coin::LTC1Q, "cafecafeca",  ".cafecafeca" },
    { Coin::DOGE, "DMoonMoon",    ".MoonMoon" },
    { Coin::DASH, "XMoonMoon",    ".MoonMoon" },
    { Coin::DGB,  "DMoonMoon",    ".MoonMoon" },
    { Coin::RVN,  "RMoonMoon",    ".MoonMoon" },
    { Coin::PPC,  "PMoonMoon",    ".MoonMoon" },
    { Coin::RDD,  "RMoonMoon",    ".MoonMoon" },
    { Coin::ATOM, "cafecafeca",   ".cafecafeca" },
    { Coin::XMR,  "4AMoonMoon",   ".dEADbeef" },
    { Coin::SOL,  "MoonMoon",     ".MoonMoon" },
    { Coin::XLM,  "GAMOONCAFE",   ".MOONCAFEMO" },
    { Coin::ALGO, "MOONCAFEMO",   ".MOONCAFEME" },
    { Coin::EGLD, "cafecafeca",   ".cafscafeca" },  // 7th from the end: q or s only
    { Coin::ONION, "cafecafeca",  nullptr },        // prefixes only
    { Coin::NPUB, "cafecafeca",   ".cafscafeca" },  // 7th from the end: q or s only
};

// What the GPU searches from: a fresh random key, its secret wiped right away
// (the benchmark never shows or keeps a key). Monero end patterns: `S` gets a
// random spend point too.
std::string benchKey(Coin coin, check::Bytes* S) {
    if (isSeedEd(coin)) {
        check::Bytes m(32);
        secureRandom(m.data(), m.size());
        const std::string k = check::toHex(m);
        wipe(m.data(), m.size());
        return k;
    }
    if (coin == Coin::ONION) {
        U256 a = newOnionScalar(), x, y;
        check::ed::affine(check::ed::mul(a, check::ed::base()), x, y);
        wipe(&a, sizeof a);
        return x.hex() + y.hex();
    }
    if (coin == Coin::XMR) {
        U256 s = newSecretBelow(check::ed::L()), x, y;
        check::ed::affine(check::ed::mul(s, check::ed::base()), x, y);
        if (S) {
            U256 s2 = newSecretBelow(check::ed::L());
            *S = check::ed::encode(check::ed::mul(s2, check::ed::base()));
            wipe(&s2, sizeof s2);
        }
        wipe(&s, sizeof s);
        return x.hex() + y.hex();
    }
    U256 s = newSecretBelow(check::secp::N());
    const std::string k = pubHex(check::secp::pubkey(s));
    wipe(&s, sizeof s);
    return k;
}

// Swallows the dispatchers' setup lines while a test runs.
struct NullBuf : std::streambuf { int overflow(int c) override { return c; } };

// One pattern on every chosen GPU at once: 2 s warm-up (clocks, the first
// launches), then `seconds` measured; the GPUs' speeds summed. 0 = stopped
// (Ctrl+C); errors go to `err`.
double benchOne(const Options& o, Coin coin, const char* pat, const std::vector<int>& devices,
                const std::string& label, std::string& err) {
    Mode mode;
    try {
        mode = Mode::matching(coin, pattern::prepare(coin, pat, o.hrp).text, o.hrp);
    } catch (const std::exception& e) {
        err = std::string(pat) + ": " + e.what();
        return 0;
    }
    mode.hrp = o.hrp;
    const bool xmrEnd = coin == Coin::XMR && mode.hasTail();
    if (xmrEnd) {                                        // the view key search alone, as app does
        std::fill(mode.data1, mode.data1 + VANITY_MAX_PATTERN, uint8_t(0));
        std::fill(mode.data2, mode.data2 + VANITY_MAX_PATTERN, uint8_t(0));
    }
    const uint32_t bs = o.blockSize ? o.blockSize : (coin == Coin::ETH || coin == Coin::TRX) ? 256 : 512;
    const double warm = 2.0, secs = o.seconds;

    std::vector<double> speed(devices.size(), 0);
    std::vector<std::string> errs(devices.size());
    std::atomic<int> finished{0};
    std::vector<std::thread> th;
    NullBuf nb;
    std::streambuf* coutBuf = std::cout.rdbuf(&nb);
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < devices.size(); ++i)
        th.emplace_back([&, i] {
            std::unique_ptr<Dispatcher> d;                   // outlives the try: the signal table never points at a freed one
            try {
                if (cudaSetDevice(devices[i]) != cudaSuccess) throw std::runtime_error("cudaSetDevice failed");
                check::Bytes S;
                d = std::make_unique<Dispatcher>(coin, mode, o.steps, bs, benchKey(coin, xmrEnd ? &S : nullptr), false, devices[i]);
                d->setQuiet(true);
                d->setFoundHandler([](const Found&) {});
                if (xmrEnd) d->setXmrSpend(S.data());
                registerDispatcher((int)i, d.get());
                if (g_abort) d->requestQuit();
                d->prepare();
                auto run = [&](double s) {               // a match (odds 1e14+) just means a new key
                    const auto start = std::chrono::steady_clock::now();
                    for (;;) {
                        const double left = s - std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                        if (left <= 0 || d->quitRequested()) break;
                        if (!d->search(left)) break;
                        if (!d->quitRequested()) d->reseed(benchKey(coin, nullptr));
                    }
                };
                run(warm);
                const uint64_t k0 = d->searchedKeys();
                const double s0 = d->searchedSeconds();
                run(secs);
                const double ds = d->searchedSeconds() - s0;
                if (!d->quitRequested() && ds > 0) speed[i] = (double)(d->searchedKeys() - k0) / ds;
            } catch (const std::exception& e) {
                errs[i] = e.what();
            }
            registerDispatcher((int)i, nullptr);
            d.reset();
            ++finished;
        });
    while (finished < (int)devices.size()) {
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << "\33[2K\r  " << label << "... " << (int)t << "s" << std::flush;
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    for (auto& t : th) t.join();
    std::cout.rdbuf(coutBuf);
    clearStatus();
    double total = 0;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (!errs[i].empty() && err.empty()) err = "GPU" + std::to_string(devices[i]) + ": " + errs[i];
        total += speed[i];
    }
    return err.empty() && !g_abort ? total : 0;
}

// vanityplate -benchmark: every coin (or -coin's), start and end patterns, a
// table to paste. Nothing to do with keys: they are random and thrown away.
int benchMain(Options& o) {
    std::vector<const BenchCase*> cases;
    Coin only{};
    if (!o.coin.empty()) {
        if (!coinFromName(o.coin, only)) {
            std::cerr << "Error: unknown coin '" << o.coin << "' (btc, bc1q, eth, trx, ltc, ltc1q, doge, dash, dgb, rvn, ppc, rdd, "
                         "atom, xmr, sol, xlm, algo, egld, onion, npub)" << std::endl;
            return 1;
        }
    }
    for (const auto& c : BENCH) if (o.coin.empty() || c.coin == only) cases.push_back(&c);
    if (o.seconds < 1 || o.seconds > 3600) { std::cerr << "Error: -seconds must be 1 to 3600" << std::endl; return 1; }
    o.hrp = "cosmos";
    std::vector<int> devices;
    if (!pickDevices(o, devices)) return 1;

#ifdef _WIN32
    const char* os = "Windows";
#else
    const char* os = "Linux";
#endif
    int drv = 0;
    cudaDriverGetVersion(&drv);
    std::cout << "VanityPlate " VANITY_VERSION " benchmark (" << os << ", CUDA driver "
              << drv / 1000 << "." << drv % 1000 / 10 << ")" << std::endl;
    for (int d : devices)
        if (!bindDevice(d, false)) return 1;
    int tests = 0;
    for (auto* c : cases) tests += c->end ? 2 : 1;
    const int perTest = o.seconds + 2;
    const int total = tests * (perTest + 1);
    std::cout << "Each test: 2s warm-up, " << o.seconds << "s measured"
              << (devices.size() > 1 ? ", all GPUs summed" : "") << ". Around "
              << (total < 60 ? std::to_string(total) + "s" : std::to_string((total + 30) / 60) + "min") << " total.\n"
              << "Random keys, not saved." << (o.usecpu ? " GPU only: -usecpu ignored." : "")
              << " Ctrl+C stops." << std::endl;
    std::cout << std::string(44, '-') << "\n"
              << "Coin    Start            End\n"
              << std::string(44, '-') << std::endl;

    signal(SIGINT, onSignal);
    signal(SIGTERM, onSignal);
    auto cell = [](double s) {
        std::string t = s > 0 ? formatKps(s) : "-";
        return t + std::string(t.size() < 17 ? 17 - t.size() : 1, ' ');
    };
    bool anyErr = false;
    for (auto* c : cases) {
        const std::string name = coinLabel(c->coin);
        std::string err;
        const double s = benchOne(o, c->coin, c->start, devices, name + " start", err);
        double e = 0;
        if (c->end && err.empty() && !g_abort) e = benchOne(o, c->coin, c->end, devices, name + " end", err);
        if (g_abort) break;
        std::string row = name + std::string(name.size() < 8 ? 8 - name.size() : 1, ' ') + cell(s);
        row += c->end ? (e > 0 ? formatKps(e) : "-") : c->coin == Coin::ONION ? "(prefixes only)" : "(as start)";
        std::cout << row << std::endl;
        if (!err.empty()) { std::cout << "  error: " << err << std::endl; anyErr = true; }
    }
    std::cout << std::string(44, '-') << std::endl;
    if (g_abort) { std::cout << "Stopped." << std::endl; return 1; }
    std::cout << "Start: 8-12 fixed chars. End: 8-11 chars." << std::endl;
    return anyErr ? 1 : 0;
}

} // namespace

int appMain(int argc, char* argv[]) {
    Run r;
    Options& o = r.o;
    try {
        const int res = parse(argc, argv, o);
        if (res == 2) return 0;
        if (res == 3) return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    if (o.benchmark) return benchMain(o);
    if (o.coin.empty()) {
        std::cerr << "Error: -coin is required (vanityplate -help shows the options)" << std::endl;
        return 1;
    }
    if (!coinFromName(o.coin, r.coin)) {
        std::cerr << "Error: unknown coin '" << o.coin << "' (btc, bc1q, eth, trx, ltc, ltc1q, doge, dash, dgb, rvn, ppc, rdd, atom, xmr, sol, xlm, algo, egld, onion, npub)" << std::endl;
        return 1;
    }
    const Coin coin = r.coin;
    o.hrp = lowerStr(o.hrp);
    if (coin == Coin::ATOM && (o.hrp.empty() || o.hrp.size() > 20 || o.hrp.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos)) {
        std::cerr << "Error: -hrp must be 1-20 letters (e.g. cosmos, osmo, juno)" << std::endl;
        return 1;
    }
    if (o.matching.empty()) {
        std::cerr << "Error: -matching is required" << std::endl;
        return 1;
    }
    if (o.count < 1 || o.hoptime < 1) {
        std::cerr << "Error: -count and -hoptime must be at least 1" << std::endl;
        return 1;
    }

    const std::string warn = pattern::oldWildcardWarning(o.matching);
    if (!warn.empty()) std::cout << warn << std::endl;
    try {
        r.pat = pattern::prepare(coin, o.matching, o.hrp);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    if (!r.pat.notice.empty()) std::cout << r.pat.notice << std::endl;

    // Three key families: secp256k1 coins, Monero (ed25519 scalar), seed coins (ed25519 seed).
    r.xmr = coin == Coin::XMR;
    r.seedCoin = isSeedEd(coin);
    r.onion = coin == Coin::ONION;

    // Bring your own public key: parse and check it before anything else.
    r.byopk = !o.pubkey.empty();
    if (r.byopk) {
        if (r.onion) {
            std::cerr << "Error: -pubkey isn't supported for onion services: Tor needs the whole expanded secret "
                         "key on the server, so the result has to be made where the secret is." << std::endl;
            return 1;
        }
        if (r.seedCoin) {
            std::cerr << "Error: -pubkey works for the secp256k1 coins and Monero, not " << coinLabel(coin)
                      << ": its search hashes the secret seed itself." << std::endl;
            return 1;
        }
        try {
            if (r.xmr) r.userS = check::ed::decode(check::fromHex(o.pubkey.size() == 64 ? o.pubkey : std::string("x")));
            else       r.userPub = check::secp::parsePubkey(o.pubkey);
        } catch (const std::exception& e) {
            std::cerr << "Error: -pubkey: " << (r.xmr ? std::string("Monero: the public spend key, 64 hex chars (as wallets show it)")
                                                      : std::string(e.what())) << std::endl;
            return 1;
        }
    }

    std::vector<int> devices;
    if (!pickDevices(o, devices)) return 1;
    r.single = devices.size() == 1;
    std::string deviceList;
    for (int d : devices) deviceList += (deviceList.empty() ? "" : ", ") + std::to_string(d);

#ifdef _WIN32
    const char* os = "Windows";
#else
    const char* os = "Linux";
#endif
    std::cout << "VanityPlate    : " << VANITY_VERSION << " (" << os << ")\n"
              << "Coin           : " << coinTitle(coin) << " (" << lowerStr(o.coin) << (coin == Coin::ATOM ? ", " + o.hrp : std::string()) << ")\n"
              << "Target pattern : " << r.pat.text << "\n"
              << "Key            : " << (r.byopk ? "your public key (-pubkey); you add the offset to your secret"
                                         : r.seedCoin ? "generated here (system random generator); the GPU searches seeds made from it"
                                         : "generated here (system random generator); the GPU only sees its public key") << "\n"
              << "Hop timeout    : " << o.hoptime << "s\n"
              << "Target count   : " << o.count << "\n"
              << "Use CPU        : " << (o.usecpu ? "yes" : "no") << "\n"
              << "CUDA device(s) : " << deviceList << "\n"
              << "Log file       : " << (o.logfile.empty() ? "none" : o.logfile) << "\n"
              << std::string(60, '-') << std::endl;
    pattern::printOdds(coin, r.pat.text, o.hrp);
    std::cout << std::string(60, '-') << std::endl;

    try {
        r.mode = Mode::matching(coin, r.pat.text, o.hrp);
        r.mode.hrp = o.hrp;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    r.blockSize = o.blockSize ? o.blockSize : (coin == Coin::ETH || coin == Coin::TRX) ? 256 : 512;
    if (r.xmr && r.mode.hasTail()) {
        // Monero end pattern: two searches, the start (data) and the end (tail).
        r.xmrEnd = true;
        r.modeStart = r.mode;
        std::fill(r.modeStart.tail1, r.modeStart.tail1 + Mode::MAX_TAIL, uint8_t(0));
        std::fill(r.modeStart.tail2, r.modeStart.tail2 + Mode::MAX_TAIL, uint8_t(0));
        r.modeEnd = r.mode;
        std::fill(r.modeEnd.data1, r.modeEnd.data1 + VANITY_MAX_PATTERN, uint8_t(0));
        std::fill(r.modeEnd.data2, r.modeEnd.data2 + VANITY_MAX_PATTERN, uint8_t(0));
        r.xmrStart = r.modeStart.targetScore() > (r.modeStart.data1[0] ? 1 : 0);
        std::cout << "Monero end pattern: " << (r.xmrStart ? "the start is searched with the spend key, then " : "")
                  << "the end with a view key of its own.\n"
                  << "  Import with 'restore from keys' (address + spend key + view key): there is no 25-word\n"
                  << "  seed for these addresses (a seed would fix the view key)." << std::endl;
        if (o.usecpu) std::cout << "Note: no CPU worker for Monero (the GPU is >100x faster); -usecpu ignored" << std::endl;
        std::cout << std::string(60, '-') << std::endl;
    }

    signal(SIGINT, onSignal);
    signal(SIGTERM, onSignal);
    for (size_t i = 0; i < devices.size(); ++i) {
        r.workers.push_back(std::make_unique<Worker>());
        r.workers.back()->device = devices[i];
    }
    for (size_t i = 0; i < r.workers.size(); ++i) {
        Worker* w = r.workers[i].get();
        w->thread = std::thread([&r, w, i]() { runWorker(r, *w, (int)i); });
    }

    int matches = 0;
    bool failed = false;
    auto lastStatus = std::chrono::steady_clock::now();
    // The estimate at this machine's speed, once per search kind: after 5 s
    // of a nonzero speed (the first launches are tuning). Monero end
    // patterns: the start and the end search each, they run at different speeds.
    const pattern::Odds od = pattern::odds(coin, r.pat.text, o.hrp);
    struct Est { double keys; const char* what; bool done = false; bool seen = false;
                 std::chrono::steady_clock::time_point since; };
    Est est[2] = { { r.xmrEnd ? od.start : od.start + od.end, r.xmrEnd ? "Start search (spend key)" : "Estimate" },
                   { r.xmrEnd ? od.end : 0.0, "End search (view key)" } };
    if (r.xmrEnd && !r.xmrStart) est[0].done = true;
    auto stageSpeed = [&](int k) {                       // summed over the GPUs
        double s = 0;
        for (auto& w : r.workers) {
            std::lock_guard<std::mutex> lk(w->mu);
            const Dispatcher* d = !r.xmrEnd ? w->d : k == 0 ? w->dStart : w->dEnd;
            if (d) s += d->speed();
        }
        return s;
    };
    auto printEstimates = [&]() {
        for (auto& w : r.workers) if (!w->ready && !w->done) return;   // every GPU searching first
        const auto now = std::chrono::steady_clock::now();
        for (int k = 0; k < 2; ++k) {
            Est& e = est[k];
            if (e.done || e.keys <= 1) continue;
            const double s = stageSpeed(k);
            if (s <= 0) continue;
            if (!e.seen) { e.seen = true; e.since = now; continue; }
            if (now - e.since < std::chrono::seconds(5)) continue;
            e.done = true;
            std::lock_guard<std::mutex> lk(r.printMu);
            clearStatus();
            std::cout << e.what << " at current speed (" << formatKps(s) << "): " << pattern::estimate(e.keys, s) << std::endl;
        }
    };
    // Search time per match: from when the GPUs start searching to the match,
    // then from that match to the next one (-count).
    bool searching = false;
    auto matchStart = std::chrono::steady_clock::now();
    while (matches < o.count && !g_abort) {
        if (!searching)
            for (auto& w : r.workers)
                if (w->ready) { searching = true; matchStart = std::chrono::steady_clock::now(); break; }
        std::deque<Hit> batch;
        {
            std::unique_lock<std::mutex> lk(r.mu);
            r.cv.wait_for(lk, std::chrono::milliseconds(250), [&] { return !r.hits.empty() || g_abort; });
            batch.swap(r.hits);
            r.busy = !batch.empty();
        }
        const auto gotAt = std::chrono::steady_clock::now();
        for (auto& h : batch) {
            if (matches >= o.count) { h.key.wipeSecrets(); continue; }
            std::vector<std::string> block;
            bool nearMiss;
            const bool ok = processHit(r, h, matches + 1, block, nearMiss);
            h.key.wipeSecrets();
            if (ok && block.size() > 3) {                    // after the header lines
                block.insert(block.begin() + 3, "Search time      : " +
                             elapsedText(std::chrono::duration<double>(gotAt - matchStart).count()));
                matchStart = gotAt;
            }
            std::lock_guard<std::mutex> lk(r.printMu);
            clearStatus();
            if (nearMiss) {
                std::cout << (r.single ? "[Hop " + std::to_string(h.hop) + "] " : "[GPU" + std::to_string(h.device) + "] ")
                          << block[0] << std::endl;
                continue;
            }
            std::cout << "\n";
            for (const auto& l : block) std::cout << l << "\n";
            std::cout << std::flush;
            if (!ok) {
                std::cout << "Not counted: the independent check disagrees with the search. Please report this." << std::endl;
                continue;
            }
            ++matches;
            if (matches >= o.count) r.stop = true;
            if (!o.logfile.empty()) {
                appendLog(o.logfile, block);
                std::cout << "Logged to        : " << o.logfile << std::endl;
            }
            if (matches < o.count) std::cout << "\nLooking for match " << matches + 1 << " of " << o.count << "..." << std::endl;
        }
        if (!batch.empty()) {
            { std::lock_guard<std::mutex> lk(r.mu); r.busy = false; }
            r.cv.notify_all();
        }
        // A worker that failed: report it; stop when none is left.
        bool anyAlive = false;
        for (auto& w : r.workers) {
            if (w->done && !w->error.empty()) {
                std::lock_guard<std::mutex> lk(r.printMu);
                clearStatus();
                std::cerr << "\nError on GPU" << w->device << ": " << w->error << std::endl;
                w->error.clear();
                failed = true;
            }
            if (!w->done) anyAlive = true;
        }
        if (!anyAlive) break;
        const auto now = std::chrono::steady_clock::now();
        if (now - lastStatus >= std::chrono::milliseconds(500)) { printEstimates(); printStatus(r); lastStatus = now; }
    }

    r.stop = true;
    for (auto& w : r.workers) {
        std::lock_guard<std::mutex> lk(w->mu);
        if (w->d) w->d->requestQuit();
    }
    for (auto& w : r.workers) if (w->thread.joinable()) w->thread.join();
    {
        std::lock_guard<std::mutex> lk(r.mu);
        for (auto& h : r.hits) h.key.wipeSecrets();
    }
    clearStatus();
    if (g_abort) std::cout << "\nAborted by user" << std::endl;
    std::cout << "\nDone! Found " << matches << " matching address(es)." << std::endl;
    if (!o.logfile.empty() && matches) std::cout << "All matches saved to: " << o.logfile << std::endl;
    return (failed && matches < o.count) ? 1 : 0;
}
