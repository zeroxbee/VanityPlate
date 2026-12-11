// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: CUDA vanity address generator, 12 address types on two curves
// (secp256k1: kernels.cu on UltrafastSecp256k1's field math; ed25519: our own
// engine, kernels_ed.cu / kernels_sol.cu / kernels_seed_end.cu)
// ============================================================================

#include <iostream>
#include <string>
#include <cctype>
#include <csignal>
#include <cuda_runtime.h>

#include "dispatcher.h"
#include "mode.h"
#include "cuda_errors.h"
#include "version.h"
#include "app.h"

static Dispatcher* g_dispatcher = nullptr;

static void signalHandler(int) {
    if (g_dispatcher) g_dispatcher->requestQuit();
}

void setActiveDispatcher(Dispatcher* d) {
    g_dispatcher = d;
    signal(SIGINT, signalHandler);
    signal(SIGTERM, signalHandler);
}

static void printUsage(const char* name) {
    std::cout << "VanityPlate " << VANITY_VERSION << std::endl;
    std::cout << "Usage: " << name << " --coin btc|bc1q|eth|trx|ltc|doge|xmr|sol|xlm|algo|egld|atom|onion [options]" << std::endl;
    std::cout << "      --coin <name>        Coin / address type (required): btc (legacy 1...), bc1q (SegWit)," << std::endl;
    std::cout << "                           eth (also every EVM chain: BNB, Polygon, Arbitrum, Base, ...)," << std::endl;
    std::cout << "                           trx (Tron T...), ltc (Litecoin L...), doge (Dogecoin D...)," << std::endl;
    std::cout << "                           dash (X...), dgb (DigiByte D...), rvn (Ravencoin R...), ppc (Peercoin P...)," << std::endl;
    std::cout << "                           rdd (Reddcoin R...), ltc1q (Litecoin SegWit ltc1q...)," << std::endl;
    std::cout << "                           xmr (Monero 4..., ed25519; -z = the seed's affine x || y)," << std::endl;
    std::cout << "                           sol (Solana), xlm (Stellar G...), algo (Algorand), egld (MultiversX erd1...):" << std::endl;
    std::cout << "                           ed25519 seeds; -z = a 64-hex master secret;" << std::endl;
    std::cout << "                           atom (Cosmos cosmos1..., other chains with --hrp)," << std::endl;
    std::cout << "                           onion (Tor v3, ed25519; -z = a0*B affine x || y, key a0 + 8 * offset)," << std::endl;
    std::cout << "                           npub (Nostr npub1..., x-only secp256k1 key; Phi 0..2)" << std::endl;
    std::cout << "      --hrp <prefix>       ATOM: the chain's address prefix (default cosmos; osmo, juno, ...)" << std::endl;
    std::cout << "  -z, --publicKey <hex>    128-char hex public key (required)" << std::endl;
    std::cout << "  --xmrspend <hex>         Monero end patterns: the public spend key (64 hex); -z = the view point" << std::endl;
    std::cout << "  -5, --matching <pattern> The address pattern, _ = any character (X is a normal character)." << std::endl;
    std::cout << "                           Shorter patterns are padded with _, e.g. 1Moon or 1Moon___dead;" << std::endl;
    std::cout << "                           one . fills with _ so the rest is the address end: .dead, 1Moon.dead" << std::endl;
    std::cout << "                           (every coin except XMR; end chars of Base58 coins cost ~half speed)" << std::endl;
    std::cout << "                           BTC: up to 34 Base58 chars; TRX / LTC / DOGE / DASH / DGB / RVN / PPC / RDD:" << std::endl;
    std::cout << "                           the same, starting T / L / D / X / D / R / P / R" << std::endl;
    std::cout << "                           ETH: up to 40 hex chars (0x optional)" << std::endl;
    std::cout << "                           BC1Q: up to 42 chars, bc1q + 32 data chars + 6 checksum chars (. = the real end);" << std::endl;
    std::cout << "                           the bc1q / erd1 lead is optional (dead = bc1qdead)" << std::endl;
    std::cout << "                           LTC1Q: like BC1Q, ltc1q + 32 data chars + 6 checksum chars (ltc1q optional)" << std::endl;
    std::cout << "                           ATOM: like BC1Q, <hrp>1 + 32 data chars + 6 checksum chars" << std::endl;
    std::cout << "                           NPUB: npub1 + 52 data chars + 6 checksum chars (npub1 optional)" << std::endl;
    std::cout << "                           XMR: up to the first 11 chars (4...); SOL: up to the first 20 chars" << std::endl;
    std::cout << "                           XLM: 56 (G + A-D + ...), ALGO: 58, EGLD: erd1 + 58 (all: . for the end)" << std::endl;
    std::cout << "  -0, --benchmark          Benchmark mode (no scoring)" << std::endl;
    std::cout << "  -I, --inverse-multiple <n> Ignored (kept for older scripts):" << std::endl;
    std::cout << "       the grid is sized to the GPU automatically" << std::endl;
    std::cout << "      --steps <n>          Groups per kernel launch (default: auto, ~25 ms)" << std::endl;
    std::cout << "       Group size is compile-time: " << (2 * VANITY_GROUP_HALF + 1) << " keys" << std::endl;
    std::cout << "  -w, --work <n>           CUDA block size (default: 512; ETH and TRX 256)" << std::endl;
    std::cout << "  -c, --usecpu             Use CPU threads for additional search" << std::endl;
    std::cout << "  -d, --device <n>         CUDA device ID to use (default: 0)" << std::endl;
    std::cout << "  -L, --list-devices       List available CUDA devices and exit" << std::endl;
    std::cout << "  -v, --version            Print the version and exit" << std::endl;
    std::cout << "  -h, --help               Show this help" << std::endl;
}

int listDevices() {
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    if (err != cudaSuccess) {
        std::cerr << "Error: CUDA initialization failed: " << cudaErrorWithHint(err) << std::endl;
        return 1;
    }
    if (deviceCount == 0) {
        std::cerr << "Error: no CUDA devices found" << std::endl;
        return 1;
    }
    std::cout << "Available CUDA devices (" << deviceCount << "):" << std::endl;
    for (int i = 0; i < deviceCount; ++i) {
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, i) == cudaSuccess) {
            std::cout << "  [" << i << "] " << p.name
                      << " - " << p.multiProcessorCount << " SMs, "
                      << (p.totalGlobalMem / (1024 * 1024)) << " MB, "
                      << "CC " << p.major << "." << p.minor
                      << (p.major * 10 + p.minor < VANITY_MIN_CC ? " (unsupported: too old)" : "")
                      << std::endl;
        }
    }
    return 0;
}

// Frontend mode: device checks and binding (the engine mode below does its own).
bool bindDevice(int deviceId, bool lowCpu) {
    int deviceCount = 0;
    cudaError_t countErr = cudaGetDeviceCount(&deviceCount);
    if (countErr != cudaSuccess) {
        std::cerr << "Error: CUDA initialization failed: " << cudaErrorWithHint(countErr) << std::endl;
        return false;
    }
    if (deviceCount == 0) {
        std::cerr << "Error: no CUDA devices found" << std::endl;
        return false;
    }
    if (deviceId < 0 || deviceId >= deviceCount) {
        std::cerr << "Error: device " << deviceId << " out of range (have " << deviceCount
                  << " device(s), valid IDs 0.." << (deviceCount - 1) << "); -list-devices shows them" << std::endl;
        return false;
    }
    cudaError_t setErr = cudaSetDevice(deviceId);
    if (setErr != cudaSuccess) {
        std::cerr << "Error: cudaSetDevice(" << deviceId << ") failed: " << cudaErrorWithHint(setErr) << std::endl;
        return false;
    }
#ifndef _WIN32
    // Linux: block instead of spin-waiting on the GPU (~1% speed, one CPU core less busy)
    if (lowCpu) cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
#else
    (void)lowCpu;
#endif
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, deviceId);
    std::cout << "GPU" << deviceId << ": " << prop.name << " (" << prop.multiProcessorCount << " SMs, "
              << (prop.totalGlobalMem / (1024 * 1024)) << " MB)" << std::endl;
    if (prop.major * 10 + prop.minor < VANITY_MIN_CC) {
        std::cerr << "Error: " << prop.name << " has compute capability " << prop.major << "." << prop.minor
                  << ", but this build needs " << VANITY_MIN_CC / 10 << "." << VANITY_MIN_CC % 10
                  << " or newer (Turing: RTX 20xx / GTX 16xx and up)." << std::endl;
        return false;
    }
    return true;
}

static int engineMain(int argc, char* argv[]);

// Engine mode when a public key is given with -z (for scripts and tests);
// everything else is the frontend (app.cpp).
int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-z" || a == "--publicKey") return engineMain(argc, argv);
    }
    return appMain(argc, argv);
}

static int engineMain(int argc, char* argv[]) {
    std::string publicKeyHex;
    std::string matchingPattern;
    bool benchmark = false;
    bool useCpu = false;
    uint32_t steps = 0;                 // 0 = auto-tune
    uint32_t blockSize = 0;            // 0 = per-coin default (BTC 512, ETH 256: best measured, RTX 5080)
    std::string coinName;
    std::string hrp = "cosmos";
    std::string xmrSpend;               // Monero end patterns: the public spend key (64 hex)
    int deviceId = 0;

    // Parse arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--coin" && i + 1 < argc) {
            coinName = argv[++i];
        } else if (arg == "--hrp" && i + 1 < argc) {
            hrp = argv[++i];
            for (auto& ch : hrp) ch = (char)tolower((unsigned char)ch);
            if (hrp.empty() || hrp.size() > 20 || hrp.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos) {
                std::cerr << "Error: --hrp must be 1-20 letters (e.g. cosmos, osmo, juno)" << std::endl;
                return 1;
            }
        } else if ((arg == "-z" || arg == "--publicKey") && i + 1 < argc) {
            publicKeyHex = argv[++i];
        } else if (arg == "--xmrspend" && i + 1 < argc) {
            xmrSpend = argv[++i];
        } else if ((arg == "-5" || arg == "--matching") && i + 1 < argc) {
            matchingPattern = argv[++i];
        } else if (arg == "-0" || arg == "--benchmark") {
            benchmark = true;
        } else if ((arg == "-I" || arg == "--inverse-multiple") && i + 1 < argc) {
            ++i;  // accepted for compatibility, no longer used
        } else if (arg == "--steps" && i + 1 < argc) {
            steps = std::stoul(argv[++i]);
        } else if ((arg == "-w" || arg == "--work") && i + 1 < argc) {
            blockSize = std::stoul(argv[++i]);
        } else if (arg == "-c" || arg == "--usecpu") {
            useCpu = true;
        } else if ((arg == "-d" || arg == "--device") && i + 1 < argc) {
            deviceId = std::stoi(argv[++i]);
        } else if (arg == "-L" || arg == "--list-devices") {
            return listDevices();
        } else if (arg == "-v" || arg == "--version") {
            std::cout << "vanityplate " << VANITY_VERSION << std::endl;
            return 0;
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            printUsage(argv[0]);
            return 1;
        }
    }

    // Validate
    for (auto& ch : coinName) ch = (char)tolower((unsigned char)ch);
    static const char* kCoins[kCoinCount] = { "btc", "eth", "bc1q", "ltc", "doge", "trx", "xmr", "sol", "xlm", "algo", "egld",
                                              "atom", "onion", "npub", "dash", "dgb", "rvn", "ppc", "rdd", "ltc1q" };
    int coinIdx = -1;
    for (int c = 0; c < kCoinCount; ++c) if (coinName == kCoins[c]) coinIdx = c;
    if (coinIdx < 0) {
        const std::string list = "btc, bc1q, eth, trx, ltc, ltc1q, doge, dash, dgb, rvn, ppc, rdd, xmr, sol, xlm, algo, egld, atom, onion, npub";
        std::cerr << (coinName.empty() ? "Error: --coin is required (" + list + ")"
                                       : "Error: unknown coin '" + coinName + "' (use " + list + ")") << std::endl;
        printUsage(argv[0]);
        return 1;
    }
    const Coin coin = (Coin)coinIdx;             // kCoins is in Coin enum order
    if (blockSize == 0) blockSize = (coin == Coin::ETH || coin == Coin::TRX) ? 256 : 512;

    if (publicKeyHex.empty()) {
        std::cerr << "Error: public key (-z) is required" << std::endl;
        printUsage(argv[0]);
        return 1;
    }
    const size_t keyLen = isSeedEd(coin) ? 64 : 128;
    if (publicKeyHex.length() != keyLen) {
        std::cerr << "Error: -z must be " << keyLen << " hex characters, got " << publicKeyHex.length() << std::endl;
        return 1;
    }
    if (!benchmark && matchingPattern.empty()) {
        std::cerr << "Error: specify --matching <pattern> or --benchmark" << std::endl;
        return 1;
    }
    // CUDA device info
    int deviceCount = 0;
    cudaError_t countErr = cudaGetDeviceCount(&deviceCount);
    if (countErr != cudaSuccess) {
        std::cerr << "Error: CUDA initialization failed: " << cudaErrorWithHint(countErr) << std::endl;
        return 1;
    }
    if (deviceCount == 0) {
        std::cerr << "Error: no CUDA devices found" << std::endl;
        return 1;
    }
    if (deviceId < 0 || deviceId >= deviceCount) {
        std::cerr << "Error: device " << deviceId << " out of range (have "
                  << deviceCount << " device(s), valid IDs 0.." << (deviceCount - 1)
                  << ")" << std::endl;
        std::cerr << "Run with --list-devices to see available GPUs." << std::endl;
        return 1;
    }

    // Bind this thread (and any future CUDA calls) to the chosen device.
    // Must be done before any other CUDA runtime call that creates state.
    cudaError_t setErr = cudaSetDevice(deviceId);
    if (setErr != cudaSuccess) {
        std::cerr << "Error: cudaSetDevice(" << deviceId << ") failed: "
                  << cudaErrorWithHint(setErr) << std::endl;
        return 1;
    }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, deviceId);
    std::cout << "VanityPlate " << VANITY_VERSION << " (" << coinLabel(coin) << ")" << std::endl;
    std::cout << "GPU" << deviceId << ": " << prop.name
              << " (" << prop.multiProcessorCount << " SMs, "
              << (prop.totalGlobalMem / (1024 * 1024)) << " MB)" << std::endl;

    if (prop.major * 10 + prop.minor < VANITY_MIN_CC) {
        std::cerr << "Error: " << prop.name << " has compute capability " << prop.major << "."
                  << prop.minor << ", but this build needs " << VANITY_MIN_CC / 10 << "."
                  << VANITY_MIN_CC % 10 << " or newer (Turing: RTX 20xx / GTX 16xx and up)."
                  << std::endl;
        return 1;
    }

    // Create mode
    Mode mode;
    try {
        mode = benchmark ? Mode::benchmark(coin) : Mode::matching(coin, matchingPattern, hrp);
        mode.hrp = hrp;
        if (!benchmark && Mode::looksLikeOldWildcards(matchingPattern))
            std::cout << "Note: the wildcard is _ and X is a normal character; "
                         "this pattern asks for literal X's (did you mean _?)" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "Mode: " << mode.name << std::endl;

    if (!benchmark) {
        std::cout << "Pattern: " << matchingPattern << std::endl;
    }

    std::cout << "Block size: " << blockSize << std::endl;

    // Install signal handler
    signal(SIGINT, signalHandler);
    signal(SIGTERM, signalHandler);

    try {
        Dispatcher dispatcher(coin, mode, steps, blockSize, publicKeyHex, useCpu, deviceId);
        g_dispatcher = &dispatcher;
        if (!xmrSpend.empty()) {                     // Monero end pattern: -z = the view point, this = S
            if (xmrSpend.size() != 64 || xmrSpend.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
                throw std::runtime_error("--xmrspend: the public spend key, 64 hex chars");
            uint8_t S[32];
            for (int i = 0; i < 32; ++i) S[i] = (uint8_t)std::stoul(xmrSpend.substr(2 * i, 2), nullptr, 16);
            dispatcher.setXmrSpend(S);
        }
        dispatcher.run();
        g_dispatcher = nullptr;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
