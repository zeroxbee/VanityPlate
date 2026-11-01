// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// CPU Worker — vanity search on all CPU threads, alongside the GPU
// BTC: compressed pubkey -> hash160 (SHA-NI SHA-256 when available) -> Base58 score
// ETH: x || y -> keccak256 (8-way AVX-512, else 4-way AVX2) -> nibble score
// ============================================================================

#include "cpu_worker.h"
#include "hex_utils.h"
#include "btc_addr_len.h"
#include "keygen.h"
#include <secp256k1/field.hpp>
#include <secp256k1/hash_accel.hpp>
#include <secp256k1/coins/keccak256.hpp>
#include "keccak_avx2.hpp"
#include "keccak_avx512.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#ifndef PF_AVX512F_INSTRUCTIONS_AVAILABLE
#define PF_AVX512F_INSTRUCTIONS_AVAILABLE 41
#endif

using FE = secp256k1::fast::FieldElement;

// secp256k1 generator point G (same values as CONST_G_X/Y but as FieldElements)
static const FE Gx = FE::from_hex("79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798");
static const FE Gy = FE::from_hex("483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8");

static const char B58_CHARS[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

// AVX-512F support (CPU + OS). Set VANITY_NO_AVX512=1 to force the AVX2 path.
static bool detectAvx512() {
    const char* off = std::getenv("VANITY_NO_AVX512");
    if (off && off[0] == '1') return false;
#if defined(_WIN32)
    return IsProcessorFeaturePresent(PF_AVX512F_INSTRUCTIONS_AVAILABLE) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

// ============================================================================
// Key layout
//
// Slot i of thread t starts at  pub + (R + t*2^160 + i*2^64) * G  and steps
// by G each round, so the point hashed in round r (0-based) is
//     pub + (R + t*2^160 + i*2^64 + r + 1) * G
// and that sum is exactly the offset reported back to the wrapper. Slots are
// 2^64 steps apart and threads 2^160 apart, so no two slots ever overlap.
//
// R is a random 255-bit offset (top bit clear, so the sum never exceeds
// 2^256). It is independent of the GPU seed: the GPU covers a few million
// ranges of < 2^50 steps in a 2^256 space, so overlap is not a practical risk.
// ============================================================================

static const int THREAD_SHIFT = 160;
static const int SLOT_SHIFT   = 64;

// k += v << (64 * limb), carrying upward. k is 4 little-endian 64-bit limbs.
static void addAtLimb(uint64_t k[4], int limb, uint64_t v) {
    for (int j = limb; j < 4 && v; j++) {
        k[j] += v;
        v = (k[j] < v) ? 1 : 0;
    }
}

// Affine point helpers — setup only, each call does a field inversion.
struct AffinePoint { FE x, y; };

static AffinePoint pointDouble(const AffinePoint& p) {
    FE lam = p.x.square() * FE::from_uint64(3) * (p.y + p.y).inverse();
    FE x = lam.square() - p.x - p.x;
    return { x, lam * (p.x - x) - p.y };
}

// p + q, falling back to doubling when p == q. p == -q (point at infinity)
// would need the random offset to cancel the public key; not handled.
static AffinePoint pointAdd(const AffinePoint& p, const AffinePoint& q) {
    if (p.x == q.x) return pointDouble(p);
    FE lam = (q.y - p.y) * (q.x - p.x).inverse();
    FE x = lam.square() - p.x - q.x;
    return { x, lam * (p.x - x) - p.y };
}

// 2^j * G for j = 0..255, built once on first use.
static const std::vector<AffinePoint>& pow2G() {
    static const std::vector<AffinePoint> table = [] {
        std::vector<AffinePoint> t(256);
        t[0] = { Gx, Gy };
        for (int j = 1; j < 256; j++) t[j] = pointDouble(t[j - 1]);
        return t;
    }();
    return table;
}

// ============================================================================
// Construction / destruction
// ============================================================================

CpuWorker::CpuWorker(Coin coin, const Mode& mode, const uint64_t pubX[4], const uint64_t pubY[4])
    : m_coin(coin)
    , m_mode(mode)
{
    std::memcpy(m_pubX, pubX, 32);
    std::memcpy(m_pubY, pubY, 32);

    // Use all hardware threads
    m_numThreads = (int)std::thread::hardware_concurrency();
    if (m_numThreads < 1) m_numThreads = 1;

    // Scoring can stop once it passes the leftmost fixed position (the GPU's
    // lastIter, expressed as an address position).
    m_firstFixedPos = 34;
    for (int pos = 1; pos < 34; pos++) {
        if (m_mode.data1[pos] != 0) { m_firstFixedPos = pos; break; }
    }
    m_useAvx512 = !usesHash160(m_coin) && detectAvx512();
    for (int pos = 26; (m_coin == Coin::BTC || isB58v(m_coin)) && pos < 34; pos++)
        if (m_mode.data1[pos] != 0) m_needChecksum = true;
}

CpuWorker::~CpuWorker() {
    stop();
}

// ============================================================================
// Start / stop
// ============================================================================

void CpuWorker::start() {
    m_quit.store(false);

    // Random 255-bit base offset R (see "Key layout" above). Public like the
    // GPU's start offset; from the system generator all the same.
    uint8_t b[32];
    secureRandom(b, sizeof b);
    for (int j = 0; j < 4; j++) {
        m_baseOffset[j] = 0;
        for (int k = 0; k < 8; ++k) m_baseOffset[j] = (m_baseOffset[j] << 8) | b[8 * j + k];
    }
    m_baseOffset[3] &= 0x7FFFFFFFFFFFFFFFULL;

    // Base point = pub + R*G, by adding 2^j*G for every set bit of R.
    const auto& P = pow2G();
    AffinePoint base = { FE::from_limbs({m_pubX[0], m_pubX[1], m_pubX[2], m_pubX[3]}),
                         FE::from_limbs({m_pubY[0], m_pubY[1], m_pubY[2], m_pubY[3]}) };
    for (int j = 0; j < 256; j++)
        if ((m_baseOffset[j / 64] >> (j % 64)) & 1)
            base = pointAdd(base, P[j]);
    std::memcpy(m_baseX, base.x.limbs().data(), 32);
    std::memcpy(m_baseY, base.y.limbs().data(), 32);

    for (int t = 0; t < m_numThreads; t++)
        m_threads.emplace_back(&CpuWorker::workerThread, this, t);

    std::cerr << "CPU: started " << m_numThreads << " worker threads (";
    if (usesHash160(m_coin))
        std::cerr << (secp256k1::hash::sha_ni_available() ? "SHA-NI" : "scalar") << " SHA-256)" << std::endl;
    else
        std::cerr << (m_useAvx512 ? "AVX-512" : "AVX2") << " keccak)" << std::endl;
}

void CpuWorker::stop() {
    m_quit.store(true);
    for (auto& t : m_threads) {
        if (t.joinable()) t.join();
    }
    m_threads.clear();
}

// ============================================================================
// Result collection
// ============================================================================

std::vector<CpuWorker::CpuResult> CpuWorker::collectResults() {
    std::lock_guard<std::mutex> lock(m_resultMutex);
    std::vector<CpuResult> out;
    out.swap(m_results);
    return out;
}

void CpuWorker::updateScoreMax(uint8_t score) {
    uint8_t current = m_scoreMax.load(std::memory_order_relaxed);
    while (score > current) {
        if (m_scoreMax.compare_exchange_weak(current, score, std::memory_order_relaxed))
            break;
    }
}

// ============================================================================
// Score an address against the pattern
//
// ETH: count of address bytes matching their nibble mask (same as the GPU's
// score_and_record_eth).
// BTC: same scoring as the GPU's score_and_record_b58 (coin_btc.cuh), so CPU and GPU
// scores mean the same thing: Base58 of hash160 || 00000000 (the checksum
// can't change positions 1-27), digits produced right to left, counting fixed
// positions that match either case until the first mismatch. Position 0 is
// always '1' and counts if the pattern fixes it.
// ============================================================================

int CpuWorker::scoreAddress(const uint8_t* h) const {
    if (m_coin == Coin::BC1Q) {
        // Data char i = bits [5i, 5i+5) of hash160 (same as score_and_record_bc1q).
        int score = 0;
        for (int i = 0; i < 32; i++) {
            if (!m_mode.data1[i]) continue;
            const int bit = 5 * i, b = bit >> 3;
            const uint32_t two = ((uint32_t)h[b] << 8) | (b + 1 < 20 ? (uint32_t)h[b + 1] : 0u);
            if (((two >> (11 - (bit & 7))) & 31u) == m_mode.data2[i]) score++;
        }
        return score;
    }
    if (isB58v(m_coin)) {
        // Versioned Base58 (as score_and_record_b58v): V = version || hash || checksum (or 0).
        uint32_t n[7];
        n[0] = b58Version(m_coin);
        for (int w = 0; w < 5; w++)
            n[w + 1] = ((uint32_t)h[4*w] << 24) | ((uint32_t)h[4*w + 1] << 16) |
                       ((uint32_t)h[4*w + 2] << 8) | (uint32_t)h[4*w + 3];
        n[6] = 0;
        if (m_needChecksum) {
            uint8_t payload[21];
            payload[0] = b58Version(m_coin);
            std::memcpy(payload + 1, h, 20);
            auto d = secp256k1::hash::sha256d(payload, 21);
            n[6] = ((uint32_t)d[0] << 24) | ((uint32_t)d[1] << 16) | ((uint32_t)d[2] << 8) | (uint32_t)d[3];
        }
        int score = m_mode.data1[0] ? 1 : 0;
        for (int pos = 33; pos >= m_firstFixedPos; --pos) {
            uint64_t rem = 0;
            for (int w = 0; w < 7; w++) {
                uint64_t cur = (rem << 32) | n[w];
                n[w] = (uint32_t)(cur / 58);
                rem = cur % 58;
            }
            uint8_t want1 = m_mode.data1[pos];
            if (want1 == 0) continue;
            char c = B58_CHARS[rem];
            if (c == (char)want1 || c == (char)m_mode.data2[pos]) ++score;
            else break;
        }
        return score;
    }
    if (m_coin == Coin::ETH) {
        int score = 0;
        for (int i = 0; i < 20; i++)
            if (m_mode.data1[i] > 0 && (h[i] & m_mode.data1[i]) == m_mode.data2[i])
                score++;
        return score;
    }

    if (!btc_address_is_34(h)) return 0;    // 33-char address: can't match (btc_addr_len.h)

    uint32_t n[6];
    for (int w = 0; w < 5; w++)
        n[w] = ((uint32_t)h[4*w] << 24) | ((uint32_t)h[4*w + 1] << 16) |
               ((uint32_t)h[4*w + 2] << 8) | (uint32_t)h[4*w + 3];
    n[5] = 0;
    if (m_needChecksum) {
        // Real Base58Check checksum: first 4 bytes of SHA256(SHA256(00 || hash160)).
        uint8_t payload[21];
        payload[0] = 0x00;
        std::memcpy(payload + 1, h, 20);
        auto d = secp256k1::hash::sha256d(payload, 21);
        n[5] = ((uint32_t)d[0] << 24) | ((uint32_t)d[1] << 16) | ((uint32_t)d[2] << 8) | (uint32_t)d[3];
    }

    int score = (m_mode.data1[0] == (uint8_t)'1') ? 1 : 0;
    for (int pos = 33; pos >= m_firstFixedPos; --pos) {
        uint64_t rem = 0;
        for (int w = 0; w < 6; w++) {
            uint64_t cur = (rem << 32) | n[w];
            n[w] = (uint32_t)(cur / 58);
            rem = cur % 58;
        }
        uint8_t want1 = m_mode.data1[pos];
        if (want1 == 0) continue;
        char c = B58_CHARS[rem];
        if (c == (char)want1 || c == (char)m_mode.data2[pos]) ++score;
        else break;
    }
    return score;
}

// ============================================================================
// Worker thread: batch iterate, hash (hash160 or keccak), score
// ============================================================================

static const int BATCH_SIZE = 512;

void CpuWorker::workerThread(int threadId) {
  try {
    // Lower priority so CUDA driver thread isn't starved
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#else
    nice(10);
#endif
    const auto& P = pow2G();

    // Thread start = base + t*2^160*G
    AffinePoint cur = { FE::from_limbs({m_baseX[0], m_baseX[1], m_baseX[2], m_baseX[3]}),
                        FE::from_limbs({m_baseY[0], m_baseY[1], m_baseY[2], m_baseY[3]}) };
    for (int b = 0; b < 32; b++)
        if (((uint32_t)threadId >> b) & 1)
            cur = pointAdd(cur, P[THREAD_SHIFT + b]);

    // Slot i = thread start + i*2^64*G
    std::vector<FE> px(BATCH_SIZE), py(BATCH_SIZE);
    for (int i = 0; i < BATCH_SIZE; i++) {
        px[i] = cur.x;
        py[i] = cur.y;
        if (i + 1 < BATCH_SIZE) cur = pointAdd(cur, P[SLOT_SHIFT]);
    }

    // Key offset of slot 0 before the first round: R + t*2^160
    uint64_t threadOffset[4] = { m_baseOffset[0], m_baseOffset[1], m_baseOffset[2], m_baseOffset[3] };
    addAtLimb(threadOffset, THREAD_SHIFT / 64, (uint64_t)threadId << (THREAD_SHIFT % 64));

    uint64_t round = 0;   // completed rounds; round r hashes slot start + (r+1)*G

    // Buffers for batch inversion + hashing
    std::vector<FE> dx(BATCH_SIZE);
    std::vector<FE> products(BATCH_SIZE);
    std::vector<FE> inv_dx(BATCH_SIZE);
    // Serialized keys, 64 bytes per slot: BTC uses 33 (02/03 || x), ETH 64 (x || y).
    std::vector<uint8_t> pubkeys(BATCH_SIZE * 64);
    std::vector<uint8_t> hashes(BATCH_SIZE * 20);   // BTC hash160 / ETH address
    const bool btc = usesHash160(m_coin);      // hash160 of the compressed key; else keccak of x || y

    bool isBenchmark = (m_mode.name == "benchmark");

    while (!m_quit.load(std::memory_order_relaxed)) {
        // --- Batch inversion ---
        for (int i = 0; i < BATCH_SIZE; i++)
            dx[i] = Gx - px[i];

        products[0] = dx[0];
        for (int i = 1; i < BATCH_SIZE; i++)
            products[i] = products[i-1] * dx[i];

        FE inv = products[BATCH_SIZE-1].inverse();

        for (int i = BATCH_SIZE - 1; i > 0; i--) {
            inv_dx[i] = inv * products[i-1];
            inv = inv * dx[i];
        }
        inv_dx[0] = inv;

        // --- Point additions + serialize ---
        for (int i = 0; i < BATCH_SIZE; i++) {
            FE dy = Gy - py[i];
            FE lambda = dy * inv_dx[i];
            FE newX = lambda.square() - px[i] - Gx;
            FE newY = lambda * (px[i] - newX) - py[i];

            if (btc) {
                pubkeys[i * 64] = (newY.limbs()[0] & 1) ? 0x03 : 0x02;
                newX.to_bytes_into(&pubkeys[i * 64 + 1]);
            } else {
                newX.to_bytes_into(&pubkeys[i * 64]);
                newY.to_bytes_into(&pubkeys[i * 64 + 32]);
            }

            px[i] = newX;
            py[i] = newY;
        }

        if (btc) {
            // --- hash160 = RIPEMD160(SHA256(pubkey)) ---
            for (int i = 0; i < BATCH_SIZE; i++)
                secp256k1::hash::hash160_33(&pubkeys[i * 64], &hashes[i * 20]);
        } else {
            // --- Keccak: 8-way AVX-512 if available, else 4-way AVX2 ---
            int i = 0;
            if (m_useAvx512) {
                for (; i + 7 < BATCH_SIZE; i += 8)
                    keccak_avx512::eth_address_x8(&pubkeys[i * 64], &hashes[i * 20]);
            }
            for (; i + 3 < BATCH_SIZE; i += 4) {
                uint8_t h0[32], h1[32], h2[32], h3[32];
                keccak_avx2::keccak256_x4(
                    &pubkeys[(i+0)*64], &pubkeys[(i+1)*64],
                    &pubkeys[(i+2)*64], &pubkeys[(i+3)*64],
                    h0, h1, h2, h3);
                std::memcpy(&hashes[(i+0)*20], h0 + 12, 20);
                std::memcpy(&hashes[(i+1)*20], h1 + 12, 20);
                std::memcpy(&hashes[(i+2)*20], h2 + 12, 20);
                std::memcpy(&hashes[(i+3)*20], h3 + 12, 20);
            }
            for (; i < BATCH_SIZE; i++) {
                auto h = secp256k1::coins::keccak256(&pubkeys[i*64], 64);
                std::memcpy(&hashes[i*20], h.data() + 12, 20);
            }
        }


        // --- Score matching ---
        if (!isBenchmark) {
            uint8_t currentMax = m_scoreMax.load(std::memory_order_relaxed);
            for (int i = 0; i < BATCH_SIZE; i++) {
                int score = scoreAddress(&hashes[i * 20]);
                if (score > (int)currentMax) {
                    // Key offset: R + t*2^160 + i*2^64 + round + 1
                    CpuResult result;
                    std::memcpy(result.hash, &hashes[i * 20], 20);
                    result.score = (uint8_t)score;

                    std::memcpy(result.privKey, threadOffset, 32);
                    addAtLimb(result.privKey, SLOT_SHIFT / 64, (uint64_t)i);
                    addAtLimb(result.privKey, 0, round + 1);

                    std::lock_guard<std::mutex> lock(m_resultMutex);
                    m_results.push_back(result);
                }
            }
        }

        round++;
        m_totalHashes.fetch_add(BATCH_SIZE, std::memory_order_relaxed);
    }
  } catch (const std::exception& e) {
      std::cerr << "CPU thread " << threadId << " exception: " << e.what() << std::endl;
  } catch (...) {
      std::cerr << "CPU thread " << threadId << " unknown exception" << std::endl;
  }
}
