// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
#include <cstdint>
#include <string>
#include <chrono>
#include <vector>
#include <mutex>
#include <memory>
#include <functional>
#include <atomic>
#include "types.h"
#include "mode.h"

class CpuWorker;

// An exact match, as the search reports it to the frontend (app.cpp). The
// final key is the frontend's job (it holds the secret): see Dispatcher::printResult.
struct Found {
    uint64_t offset[4];   // secp256k1 / Monero: the key offset (seed + id * 2^192 + offset), 4 x 64-bit LE
    uint64_t index;       // seed coins: the seed index (master[24..31] + index)
    int variant;          // secp256k1: GLV / negation variant 0..5
    int score;
    std::string shown;    // the address (or scored prefix) as the search computed it
    bool cpu;             // found by the CPU worker
};

class Dispatcher {
public:
    // steps = groups per kernel launch per thread; 0 = auto-tune (~25 ms/launch)
    Dispatcher(Coin coin, const Mode& mode, uint32_t steps,
               uint32_t blockSize, const std::string& publicKeyHex,
               bool useCpu = false, int deviceId = 0);
    ~Dispatcher();

    // Engine mode (-z): prepare, then search until a match or Ctrl+C, printing
    // every better result (lines meant for scripts).
    void run();
    void requestQuit() { m_quit = true; }

    // Frontend mode: exact matches go to the handler instead of the console
    // (set it before prepare()); better-but-partial results stay quiet.
    void setFoundHandler(std::function<void(const Found&)> h) { m_onFound = std::move(h); }
    void prepare();                                   // allocate, build tables, start centers, tune
    // Search for up to `seconds` (0 = no limit). True when the handler got a match.
    bool search(double seconds);
    // A new public key (seed coins: master secret): fresh centers and scores,
    // the tables and the tuned launch size stay.
    void reseed(const std::string& publicKeyHex);
    bool quitRequested() const { return m_quit; }
    // Monero end patterns (stage 2, kernels_xmr_end.cu): the public spend key S
    // (32 bytes as in the address), before prepare(); again later for a new S.
    void setXmrSpend(const uint8_t S[32]);
    // Several searches at once (-allgpus): the frontend prints one status line
    // for all of them, so each dispatcher keeps its speed to itself.
    void setQuiet(bool quiet) { m_quiet = quiet; }
    double speed() const { return m_speed; }            // keys/s, GPU + CPU worker, updated twice a second
    // GPU keys and seconds of the finished searches (-benchmark: read between searches).
    uint64_t searchedKeys() const { return m_searchHashes; }
    double searchedSeconds() const { return m_searchSecs; }

private:
    // Compute derived constants from G_x, G_y using host-side bignum
    void computeConstants();

    // GPU memory management
    void allocateDevice();
    void freeDevice();

    // Kernel dispatch cycle
    void initDevice();
    void dispatch(uint32_t steps);
    void handleResults();
    void printSpeed();
    void printResult(const Result& r, int score);
    void resultKey(const Result& r, uint64_t res[4]) const;
    void uploadScoreMax();
    void countHits(double seconds);   // test only (VANITY_COUNT_HITS), see dispatcher.cu
    uint8_t scoreFloor() const;    // the score to beat at the start (see dispatcher.cu)
    void parseKey(const std::string& publicKeyHex);
    std::string formatAddress(const uint8_t hash[20]) const;   // BTC Base58Check / ETH 0x-hex

    // Configuration
    Coin m_coin;
    Mode m_mode;
    bool m_btcChecksum = false;    // BTC pattern fixes a position >= 26: checksum kernel
    bool m_end = false;            // seed coin pattern with an end part: kernels_seed_end.cu
    bool m_xmrEnd = false;         // Monero pattern with an end part: kernels_xmr_end.cu (view key search)
    uint8_t m_xmrS[32] = {};       // ... and the spend key it pairs with
    bool m_xmrSSet = false, m_allocated = false;
    uint32_t m_steps;              // groups per launch per thread (0 until tuned)
    uint32_t m_blockSize;
    uint32_t m_threads = 0;        // one full wave: SMs * blocks/SM * blockSize

    // Public key (4x64-bit LE limbs)
    uint64_t m_pubX[4];
    uint64_t m_pubY[4];

    // Seed
    Seed m_seed;

    // Derived constants (4x64-bit LE limbs)
    uint64_t m_negGx[4];
    uint64_t m_negGy[4];
    uint64_t m_neg2Gy[4];
    uint64_t m_tripleNegGx[4];
    uint64_t m_beta2[4];        // beta^2 = -beta - 1 (mod p)

    // GPU buffers
    uint64_t* m_dPrecomp = nullptr;
    uint64_t* m_dCenters = nullptr;  // x[4], y[4] per thread
    Result*   m_dResult = nullptr;
    uint8_t*  m_dData1 = nullptr;    // mode mask
    uint8_t*  m_dData2 = nullptr;    // mode expected

    // Host result buffer
    std::vector<Result> m_hostResult;

    // CUDA stream
    cudaStream_t m_stream = nullptr;

    // State
    std::atomic<bool> m_quit{false};   // Ctrl+C or the frontend (other threads)
    bool m_quiet = false;
    std::atomic<double> m_speed{0.0};
    bool m_hit = false;                // frontend mode: the handler got a match
    std::function<void(const Found&)> m_onFound;
    uint64_t m_stepBase = 0;       // steps completed per thread so far
    uint8_t m_scoreMax = 0;

    // Speed tracking
    std::chrono::steady_clock::time_point m_timeStart;
    uint64_t m_totalHashes = 0;
    // The speed counts search() time only: a dispatcher can wait between
    // searches (the frontend's other Monero stage, a hop being checked).
    double m_searchSecs = 0;                 // finished searches
    uint64_t m_searchHashes = 0;
    bool m_inSearch = false;                 // and the running one, since:
    std::chrono::steady_clock::time_point m_searchStart;
    uint64_t m_searchHashes0 = 0;
    std::chrono::steady_clock::time_point m_lastSpeedPrint;

    // CPU worker (optional, enabled with --usecpu)
    bool m_useCpu = false;
    std::unique_ptr<CpuWorker> m_cpuWorker;

    // CUDA device ID (used for status print only; binding is done in main.cpp)
    int m_deviceId = 0;
};
