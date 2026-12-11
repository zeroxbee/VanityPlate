// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate CUDA kernels: the secp256k1 coins (BTC, bc1q, ETH, Tron, LTC, DOGE, Cosmos)
// Split-key search with affine adds + one batch inversion (the design idea of
// profanity2, github.com/1inch/profanity2), fused into one step kernel
// per coin, on UltrafastSecp256k1's field arithmetic. The coin-specific hash
// and scoring live in coin_btc.cuh / coin_eth.cuh; each coin gets its own
// compiled step kernel (no coin branches on the GPU).
// ============================================================================

#include "kernels.h"
#include "types.h"
#include <type_traits>

// Ultrafast's field arithmetic (4x64-bit, PTX intrinsics). On sm_120 and newer
// its field_mul / field_sqr run our PTX versions (field_ptx.cuh, through a
// hook in third_party: see third_party/README.md).
#define VANITY_FIELD_PTX
#include "field_ptx.cuh"
#include "secp256k1.cuh"
// SHA256 + RIPEMD160 for Bitcoin hash160
#include "hash160.cuh"
#include "btc_addr_len.h"

using secp256k1::cuda::FieldElement;
using secp256k1::cuda::field_mul;
using secp256k1::cuda::field_sqr;
using secp256k1::cuda::field_add;
using secp256k1::cuda::field_sub;
using secp256k1::cuda::field_inv;
using secp256k1::cuda::field_is_zero;

// ============================================================================
// Device constants — uploaded once at startup by uploadConstants()
// ============================================================================
__constant__ FieldElement d_negGx;         // p - G_x
__constant__ FieldElement d_negGy;         // p - G_y
__constant__ FieldElement d_neg2Gy;        // -(2 * G_y) mod p
__constant__ FieldElement d_tripleNegGx;   // 3 * (p - G_x) mod p
__constant__ FieldElement d_beta;          // GLV beta: phi(P).x = beta * P.x (mod p)
__constant__ FieldElement d_beta2;         // beta^2 = -beta - 1 (mod p): phi^2(P).x

// Fused-step tables: d_iGx/y[i-1] = i*G for
// i = 1..VANITY_GROUP_HALF, d_stepGx/y = (2*VANITY_GROUP_HALF + 1)*G, which
// moves a thread's center to its next group. Built once by vanity_build_table.
// All lanes of a warp read the same entry at the same time (broadcast).
__constant__ FieldElement d_iGx[VANITY_GROUP_HALF];
__constant__ FieldElement d_iGy[VANITY_GROUP_HALF];
__constant__ FieldElement d_stepGx;
__constant__ FieldElement d_stepGy;

#ifdef VANITY_DEBUG_HITS
// ============================================================================
// Test instrumentation (debug builds only: build.sh with
// NVCC_EXTRA=-DVANITY_DEBUG_HITS). Records every address whose hash starts
// with 0x0000 (1 in 65536) with its thread, key offset and GLV flag, so a test
// can check exact keys, uniqueness and coverage. Never in release builds.
// ============================================================================
struct DebugHit { uint32_t id; uint32_t phi; uint64_t offset; uint8_t hash[20]; uint8_t pad[4]; };
__device__ DebugHit* d_dbgHits;
__device__ unsigned long long d_dbgCount;
__device__ unsigned long long d_dbgCap;

__device__ __forceinline__ void debug_hit(const uint8_t h[20], uint32_t phi, uint32_t id, uint64_t offset) {
    if (h[0] == 0 && h[1] == 0) {
        unsigned long long k = atomicAdd(&d_dbgCount, 1ULL);
        if (k < d_dbgCap) {
            DebugHit& d = d_dbgHits[k];
            d.id = id; d.phi = phi; d.offset = offset;
            for (int i = 0; i < 20; ++i) d.hash[i] = h[i];
        }
    }
}
#endif

// Score matching pattern, in __constant__ for the fused step kernel.
// BTC (34 positions, Base58):
//   data1[i] = primary expected ASCII char (0 = wildcard at this position)
//   data2[i] = alt-case form of the same char (0 if no case pair exists,
//              e.g. for digits or for letters whose flipped case is not in
//              the Base58 alphabet). Kernel matches digit if it equals
//              data1[i] OR data2[i]. Makes pattern matching case-insensitive.
// ETH (first 20 bytes used): data1[i] = nibble mask, data2[i] = expected value.
__constant__ uint8_t d_scoreData1[34];
__constant__ uint8_t d_scoreData2[34];
__constant__ uint8_t d_scoreMax;           // minimum score to beat
__constant__ uint8_t d_scoreEnabled;       // 0 = benchmark mode, 1 = matching mode

// Start / end of a step launch (vanity_step_body): nothing, except for the
// Base58 checksum kernels' queue (coin_btc.cuh).
struct NoStepHooks {
    static __device__ __forceinline__ void begin() {}
    static __device__ __forceinline__ void finish(uint32_t, Result* __restrict__) {}
};

#include "coin_btc.cuh"
#include "coin_bc1q.cuh"
#include "coin_eth.cuh"
#include "coin_b58v.cuh"
#include "coin_npub.cuh"

// Does the coin read y? Yes unless it says kNeedsY = false (npub scores x only:
// the walk then skips y for every point but the center).
template <class C, class = void> struct CoinNeedsY : std::true_type {};
template <class C> struct CoinNeedsY<C, std::void_t<decltype(C::kNeedsY)>> : std::integral_constant<bool, C::kNeedsY> {};

// ============================================================================
// Host-callable: upload constants to __constant__ memory
// ============================================================================
void uploadConstants(
    const uint64_t negGx[4],
    const uint64_t negGy[4],
    const uint64_t neg2Gy[4],
    const uint64_t tripleNegGx[4],
    const uint64_t beta[4],
    const uint64_t beta2[4])
{
    cudaMemcpyToSymbol(d_negGx, negGx, sizeof(FieldElement));
    cudaMemcpyToSymbol(d_negGy, negGy, sizeof(FieldElement));
    cudaMemcpyToSymbol(d_neg2Gy, neg2Gy, sizeof(FieldElement));
    cudaMemcpyToSymbol(d_tripleNegGx, tripleNegGx, sizeof(FieldElement));
    cudaMemcpyToSymbol(d_beta, beta, sizeof(FieldElement));
    cudaMemcpyToSymbol(d_beta2, beta2, sizeof(FieldElement));
}

void uploadScoreConfig(const uint8_t data1[34], const uint8_t data2[34],
                       uint8_t scoreMax, bool enabled,
                       uint8_t p1_lo, uint8_t p1_hi,
                       uint8_t lastIter) {
    cudaMemcpyToSymbol(d_scoreData1, data1, 34);
    cudaMemcpyToSymbol(d_scoreData2, data2, 34);
    cudaMemcpyToSymbol(d_scoreMax, &scoreMax, 1);
    uint8_t en = enabled ? 1 : 0;
    cudaMemcpyToSymbol(d_scoreEnabled, &en, 1);
    cudaMemcpyToSymbol(d_p1_lo, &p1_lo, 1);
    cudaMemcpyToSymbol(d_p1_hi, &p1_hi, 1);
    cudaMemcpyToSymbol(d_lastIter, &lastIter, 1);
}

void uploadPrefixGate(const uint64_t* lo, const uint64_t* hi, uint32_t count, uint8_t prefixLen) {
    if (count > VANITY_MAX_GATE) count = VANITY_MAX_GATE;
    if (count) {
        cudaMemcpyToSymbol(d_gateLo, lo, count * sizeof(uint64_t));
        cudaMemcpyToSymbol(d_gateHi, hi, count * sizeof(uint64_t));
    }
    cudaMemcpyToSymbol(d_gateCount, &count, sizeof(count));
    cudaMemcpyToSymbol(d_prefixLen, &prefixLen, 1);
}

// bc1q / Cosmos checksum patterns (coin_bc1q.cuh, after uploadPrefixGate: the
// same slots): polymod state after the prefix, checksum target / mask, fixed data chars.
void uploadBech32Checksum(uint32_t init, uint32_t target, uint32_t mask, uint32_t dataFixed) {
    const uint64_t lo[2] = { init, target }, hi = mask;
    cudaMemcpyToSymbol(d_gateLo, lo, sizeof(lo));
    cudaMemcpyToSymbol(d_gateHi, &hi, sizeof(hi));
    cudaMemcpyToSymbol(d_gateCount, &dataFixed, sizeof(dataFixed));
}

// Nostr npub (coin_npub.cuh): x's mask / value (4 limbs each, little-endian),
// the bech32 checksum data (polymod state after "npub", target, mask) and the
// score of a match (the fixed chars).
void uploadNpubPattern(const uint64_t mask[4], const uint64_t value[4],
                       uint32_t chkInit, uint32_t chkTarget, uint32_t chkMask, uint32_t target) {
    const uint64_t lo[6] = { mask[0], mask[1], mask[2], mask[3], chkInit, chkTarget };
    const uint64_t hi[5] = { value[0], value[1], value[2], value[3], chkMask };
    cudaMemcpyToSymbol(d_gateLo, lo, sizeof(lo));
    cudaMemcpyToSymbol(d_gateHi, hi, sizeof(hi));
    cudaMemcpyToSymbol(d_gateCount, &target, sizeof(target));
}

void uploadB58Version(uint8_t version) {
    cudaMemcpyToSymbol(d_scoreData2, &version, 1);   // = d_b58version, see coin_b58v.cuh
}

void updateScoreMax(uint8_t scoreMax) {
    cudaMemcpyToSymbol(d_scoreMax, &scoreMax, 1);
}

// ============================================================================
// Host-callable: upload precomp table to GPU global memory
// ============================================================================
uint64_t* uploadPrecomp(const uint64_t precomp[][8], size_t count) {
    uint64_t* d_ptr = nullptr;
    size_t bytes = count * 8 * sizeof(uint64_t);
    cudaMalloc(&d_ptr, bytes);
    cudaMemcpy(d_ptr, precomp, bytes, cudaMemcpyHostToDevice);
    return d_ptr;
}

// ============================================================================
// Device helper: affine point addition (init / table build only, not perf-critical)
// r = p + o for affine points with different x (p != +-o): the init sums
// distinct multiples of G, where equal x only happens with negligible
// probability; doublings go through point_double_affine.
// ============================================================================
__device__ void point_add_affine(
    FieldElement* rx, FieldElement* ry,
    const FieldElement* px, const FieldElement* py,
    const FieldElement* ox, const FieldElement* oy)
{
    FieldElement tmp, newX, newY;

    // lambda = (oy - py) / (ox - px)
    field_sub(ox, px, &tmp);
    field_inv(&tmp, &tmp);
    field_sub(oy, py, &newX);
    field_mul(&tmp, &newX, &tmp);

    // newX = lambda^2 - px - ox
    field_sqr(&tmp, &newX);
    field_sub(&newX, px, &newX);
    field_sub(&newX, ox, &newX);

    // newY = lambda * (px - newX) - py
    field_sub(px, &newX, &newY);
    field_mul(&newY, &tmp, &newY);
    field_sub(&newY, py, &newY);

    *rx = newX;
    *ry = newY;
}

// ============================================================================
// Device helper: k * G from the byte table (precomp.cpp, tools/gen_precomp.py):
// one table point per nonzero byte of k (entry B * 255 + byte - 1 for byte
// position B = 0..31), summed with affine additions. false for k = 0.
// ============================================================================
__device__ bool table_mul_g(const uint64_t* precomp, const uint64_t k[4], FieldElement* rx, FieldElement* ry)
{
    bool any = false;
    for (int B = 0; B < 32; ++B) {
        const uint32_t byte = (uint32_t)(k[B >> 3] >> (8 * (B & 7))) & 0xFF;
        if (!byte) continue;
        const uint64_t* e = precomp + ((size_t)B * 255 + byte - 1) * 8;
        FieldElement ex, ey;
        for (int l = 0; l < 4; ++l) { ex.limbs[l] = e[l]; ey.limbs[l] = e[4 + l]; }
        if (any) point_add_affine(rx, ry, rx, ry, &ex, &ey);
        else     { *rx = ex; *ry = ey; any = true; }
    }
    return any;
}

// ============================================================================
// Device helper: affine point doubling (table build only, not perf-critical)
// lambda = 3x^2 / 2y;  x' = lambda^2 - 2x;  y' = lambda*(x - x') - y
// ============================================================================
__device__ void point_double_affine(FieldElement* rx, FieldElement* ry,
                                    const FieldElement* px, const FieldElement* py)
{
    FieldElement t, lam, x3, y3;
    field_sqr(px, &t);
    field_add(&t, &t, &lam);
    field_add(&lam, &t, &lam);          // 3x^2
    field_add(py, py, &t);              // 2y
    field_inv(&t, &t);
    field_mul(&lam, &t, &lam);
    field_sqr(&lam, &x3);
    field_sub(&x3, px, &x3);
    field_sub(&x3, px, &x3);
    field_sub(px, &x3, &t);
    field_mul(&lam, &t, &y3);
    field_sub(&y3, py, &y3);
    *rx = x3;
    *ry = y3;
}

// ============================================================================
// Kernel: vanity_build_table
// One thread builds the fused-step tables once at startup: i*G for
// i = 1..H by repeated addition (2G by doubling, since the affine add formula
// divides by zero for P + P), then (H+1)*G and (2H+1)*G = H*G + (H+1)*G.
// Output layout (uint64 limbs): x of i*G at [(i-1)*4], y at [(H + i-1)*4],
// (2H+1)*G x at [2H*4], y at [2H*4 + 4]. The host copies it to __constant__.
// ============================================================================
__global__ void vanity_build_table(const uint64_t* __restrict__ precomp,
                                   uint64_t* __restrict__ table)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int H = VANITY_GROUP_HALF;

    FieldElement gx, gy, px, py;            // precomp entry 0 is G
    for (int l = 0; l < 4; ++l) { gx.limbs[l] = precomp[l]; gy.limbs[l] = precomp[4 + l]; }

    px = gx; py = gy;
    for (int i = 1; i <= H; ++i) {
        if (i == 2)     point_double_affine(&px, &py, &gx, &gy);
        else if (i > 2) point_add_affine(&px, &py, &px, &py, &gx, &gy);
        for (int l = 0; l < 4; ++l) {
            table[(i - 1) * 4 + l]     = px.limbs[l];
            table[(H + i - 1) * 4 + l] = py.limbs[l];
        }
    }
    // px,py = H*G.  (H+1)*G = H*G + G, then (2H+1)*G = (H+1)*G + H*G.
    FieldElement qx, qy;
    point_add_affine(&qx, &qy, &px, &py, &gx, &gy);
    point_add_affine(&qx, &qy, &qx, &qy, &px, &py);
    for (int l = 0; l < 4; ++l) {
        table[2 * H * 4 + l]     = qx.limbs[l];
        table[2 * H * 4 + 4 + l] = qy.limbs[l];
    }
}

// ============================================================================
// Kernel: vanity_init
// Sets up each thread's group center for vanity_step:
//   C_t = pub + (seed + t*2^192 + H) * G
// k*G comes from the byte table (table_mul_g); the +H*G uses the step table,
// so vanity_build_table must have been uploaded.
// ============================================================================
__global__ void vanity_init(
    const uint64_t* __restrict__ precomp,
    uint64_t* __restrict__ centers,      // output: x[4], y[4] per thread
    Result* __restrict__ result,
    uint32_t count,
    uint64_t seed0, uint64_t seed1, uint64_t seed2, uint64_t seed3,
    uint64_t pubX0, uint64_t pubX1, uint64_t pubX2, uint64_t pubX3,
    uint64_t pubY0, uint64_t pubY1, uint64_t pubY2, uint64_t pubY3)
{
    const size_t id = blockIdx.x * blockDim.x + threadIdx.x;

    // Zero result buffer (only the first few threads need to do this)
    if (id < VANITY_MAX_SCORE + 1) {
        result[id].found = 0;
        result[id].foundId = 0;
        result[id].variant = 0;
        result[id].offset = 0;
        for (int i = 0; i < 20; ++i)
            result[id].foundHash[i] = 0;
    }
    if (id >= count) return;

    // Base public key
    FieldElement px, py;
    px.limbs[0] = pubX0; px.limbs[1] = pubX1; px.limbs[2] = pubX2; px.limbs[3] = pubX3;
    py.limbs[0] = pubY0; py.limbs[1] = pubY1; py.limbs[2] = pubY2; py.limbs[3] = pubY3;

    // P += k*G for k = seed + id*2^192 (the host adds foundId to the top limb the same way)
    const uint64_t k[4] = { seed0, seed1, seed2, seed3 + id };
    FieldElement rx, ry;
    if (table_mul_g(precomp, k, &rx, &ry))
        point_add_affine(&px, &py, &px, &py, &rx, &ry);

    // Center = P + H*G, so the thread's first group covers keys seed..seed+2H
    point_add_affine(&px, &py, &px, &py,
                     &d_iGx[VANITY_GROUP_HALF - 1], &d_iGy[VANITY_GROUP_HALF - 1]);

    const size_t base = id * 8;
    for (int l = 0; l < 4; ++l) {
        centers[base + l]     = px.limbs[l];
        centers[base + 4 + l] = py.limbs[l];
    }
}

// ============================================================================
// Kernel: vanity_step  (fused: batch inversion + EC adds + hash + score)
// Each thread owns a group center C and, per step, covers the 2H+1 consecutive
// keys C + i*G (i = -H..H), then moves C by (2H+1)*G.
// One Montgomery batch inversion per step over the x differences
//   e_0 = stepGx - Cx  (to move the center),   e_i = iGx - Cx  (i = 1..H).
// Each inverse is consumed right away in the backward pass, and e_i^-1 serves
// both C + iG and C - iG (same x difference), so only the forward prefix
// products are stored: 8 KB per thread at H = 256, read back moments later.
// Key offset of C + iG in step s: (stepBase + s)*(2H+1) + H + i.
// ============================================================================
template <class Coin>
__device__ __forceinline__ void vanity_step_body(
    uint64_t* __restrict__ centers,
    Result* __restrict__ result,
    uint32_t count,
    uint32_t steps,
    uint64_t stepBase)
{
    const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    constexpr int H = VANITY_GROUP_HALF;
    Coin::begin();

    FieldElement cx, cy;
    for (int l = 0; l < 4; ++l) {
        cx.limbs[l] = centers[(size_t)id * 8 + l];
        cy.limbs[l] = centers[(size_t)id * 8 + 4 + l];
    }

    FieldElement prefix[H + 1];          // prefix[k] = e_0 * e_1 * ... * e_k

    for (uint32_t s = 0; s < steps; ++s) {
        const uint64_t base = (stepBase + s) * (uint64_t)(2 * H + 1) + H;  // offset of C

        // Forward: prefix products of the x differences
        field_sub(&d_stepGx, &cx, &prefix[0]);
        for (int i = 1; i <= H; ++i) {
            FieldElement e;
            field_sub(&d_iGx[i - 1], &cx, &e);
            field_mul(&prefix[i - 1], &e, &prefix[i]);
        }
        FieldElement inv;
        field_inv(&prefix[H], &inv);     // (e_0 * ... * e_H)^-1

        Coin::hash_and_score(cx, cy, base, id, result);     // the center itself (i = 0)

        // Backward: e_i^-1 = inv * prefix[i-1], then strip e_i from inv
        for (int i = H; i >= 1; --i) {
            FieldElement e, ei, t, lam, x3, y3;
            field_sub(&d_iGx[i - 1], &cx, &e);
            field_mul(&inv, &prefix[i - 1], &ei);
            field_mul(&inv, &e, &inv);

            // sgn 0: C + iG, lam = (iGy - Cy) / e_i
            //        x3 = lam^2 - Cx - iGx,  y3 = lam*(Cx - x3) - Cy
            // sgn 1: C - iG = C + (iGx, -iGy). With mu = (iGy + Cy) / e_i, lam = -mu:
            //        x3 = mu^2 - Cx - iGx,   y3 = mu*(x3 - Cx) - Cy
            #pragma unroll 1
            for (int sgn = 0; sgn < 2; ++sgn) {
                if (sgn == 0) field_sub(&d_iGy[i - 1], &cy, &t);
                else          field_add(&d_iGy[i - 1], &cy, &t);
                field_mul(&t, &ei, &lam);
                field_sqr(&lam, &x3);
                field_sub(&x3, &cx, &x3);
                field_sub(&x3, &d_iGx[i - 1], &x3);
                if (sgn == 0) field_sub(&cx, &x3, &t);
                else          field_sub(&x3, &cx, &t);
                if (CoinNeedsY<Coin>::value) {
                    field_mul(&lam, &t, &y3);
                    field_sub(&y3, &cy, &y3);
                } else {
                    y3 = cy;                     // not read: npub scores x only
                }
                Coin::hash_and_score(x3, y3, sgn == 0 ? base + i : base - i, id, result);
            }
        }

        // inv is now e_0^-1: move the center, C += (2H+1)*G
        {
            FieldElement t, lam, x3, y3;
            field_sub(&d_stepGy, &cy, &t);
            field_mul(&t, &inv, &lam);
            field_sqr(&lam, &x3);
            field_sub(&x3, &cx, &x3);
            field_sub(&x3, &d_stepGx, &x3);
            field_sub(&cx, &x3, &t);
            field_mul(&lam, &t, &y3);
            field_sub(&y3, &cy, &y3);
            cx = x3;
            cy = y3;
        }
    }
    Coin::finish(id, result);

    for (int l = 0; l < 4; ++l) {
        centers[(size_t)id * 8 + l]     = cx.limbs[l];
        centers[(size_t)id * 8 + 4 + l] = cy.limbs[l];
    }
}

// BTC: __launch_bounds__(512, 1) caps registers at 128 so two 256- or one 512-thread
// block fit per SM. It's a safety net: vanity_step needs ~117 registers with
// no spills (sm_120). Above 128, occupancy halves and every pattern loses ~10%.
__global__ __launch_bounds__(512, 1) void vanity_step_btc(
    uint64_t* __restrict__ centers,
    Result* __restrict__ result,
    uint32_t count,
    uint32_t steps,
    uint64_t stepBase)
{
    vanity_step_body<BtcCoin>(centers, result, count, steps, stepBase);
}

// BTC with the real Base58Check checksum (patterns fixing a position >= 26,
// see coin_btc.cuh): same bounds.
__global__ __launch_bounds__(512, 1) void vanity_step_btc_cs(
    uint64_t* __restrict__ centers,
    Result* __restrict__ result,
    uint32_t count,
    uint32_t steps,
    uint64_t stepBase)
{
    vanity_step_body<BtcChecksumCoin>(centers, result, count, steps, stepBase);
}

// BC1Q (bech32 SegWit): BTC's hash160 with 5-bit compares instead of Base58;
// same bounds as BTC.
__global__ __launch_bounds__(512, 1) void vanity_step_bc1q(
    uint64_t* __restrict__ centers,
    Result* __restrict__ result,
    uint32_t count,
    uint32_t steps,
    uint64_t stepBase)
{
    vanity_step_body<Bc1qCoin>(centers, result, count, steps, stepBase);
}

// BC1Q / ATOM with the bech32 checksum (patterns that fix the address end,
// see coin_bc1q.cuh): same bounds.
__global__ __launch_bounds__(512, 1) void vanity_step_bc1q_cs(
    uint64_t* __restrict__ centers,
    Result* __restrict__ result,
    uint32_t count,
    uint32_t steps,
    uint64_t stepBase)
{
    vanity_step_body<Bc1qChecksumCoin>(centers, result, count, steps, stepBase);
}

// Litecoin / Dogecoin (hash160 + versioned Base58, coin_b58v.cuh): BTC's bounds.
__global__ __launch_bounds__(512, 1) void vanity_step_b58v(
    uint64_t* __restrict__ centers, Result* __restrict__ result,
    uint32_t count, uint32_t steps, uint64_t stepBase)
{
    vanity_step_body<B58vH160Coin>(centers, result, count, steps, stepBase);
}
__global__ __launch_bounds__(512, 1) void vanity_step_b58v_cs(
    uint64_t* __restrict__ centers, Result* __restrict__ result,
    uint32_t count, uint32_t steps, uint64_t stepBase)
{
    vanity_step_body<B58vH160CsCoin>(centers, result, count, steps, stepBase);
}

// Nostr npub (coin_npub.cuh): no hash, x only; same bounds as BTC (112 registers
// on sm_120, no spills; 80- or 64-register caps for more warps measured 1-5% slower).
__global__ __launch_bounds__(512, 1) void vanity_step_npub(
    uint64_t* __restrict__ centers, Result* __restrict__ result,
    uint32_t count, uint32_t steps, uint64_t stepBase)
{
    vanity_step_body<NpubCoin>(centers, result, count, steps, stepBase);
}
__global__ __launch_bounds__(512, 1) void vanity_step_npub_cs(
    uint64_t* __restrict__ centers, Result* __restrict__ result,
    uint32_t count, uint32_t steps, uint64_t stepBase)
{
    vanity_step_body<NpubChecksumCoin>(centers, result, count, steps, stepBase);
}

// Tron (keccak + versioned Base58): no cap, like ETH.
__global__ void vanity_step_trx(
    uint64_t* __restrict__ centers, Result* __restrict__ result,
    uint32_t count, uint32_t steps, uint64_t stepBase)
{
    vanity_step_body<TrxCoin>(centers, result, count, steps, stepBase);
}
__global__ void vanity_step_trx_cs(
    uint64_t* __restrict__ centers, Result* __restrict__ result,
    uint32_t count, uint32_t steps, uint64_t stepBase)
{
    vanity_step_body<TrxCsCoin>(centers, result, count, steps, stepBase);
}

// ETH: no cap. Keccak is register-heavy (161 regs, one 256-thread block per
// SM); capping at 128 measured no gain.
__global__ void vanity_step_eth(
    uint64_t* __restrict__ centers,
    Result* __restrict__ result,
    uint32_t count,
    uint32_t steps,
    uint64_t stepBase)
{
    vanity_step_body<EthCoin>(centers, result, count, steps, stepBase);
}

// ============================================================================
// Launch wrappers
// ============================================================================
void launchBuildTable(const uint64_t* d_precomp, uint64_t* d_table, cudaStream_t stream)
{
    vanity_build_table<<<1, 1, 0, stream>>>(d_precomp, d_table);
}

void uploadStepTables(const uint64_t* d_table)
{
    const size_t fe = 4;   // uint64 limbs per field element
    const size_t H = VANITY_GROUP_HALF;
    cudaMemcpyToSymbol(d_iGx,    d_table,                H * fe * sizeof(uint64_t), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(d_iGy,    d_table + H * fe,       H * fe * sizeof(uint64_t), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(d_stepGx, d_table + 2 * H * fe,       fe * sizeof(uint64_t), 0, cudaMemcpyDeviceToDevice);
    cudaMemcpyToSymbol(d_stepGy, d_table + 2 * H * fe + fe,  fe * sizeof(uint64_t), 0, cudaMemcpyDeviceToDevice);
}

void launchInit(
    const uint64_t* d_precomp,
    uint64_t* d_centers,
    Result* d_result,
    const Seed& seed,
    const uint64_t pubX[4],
    const uint64_t pubY[4],
    uint32_t count,
    uint32_t blockSize,
    cudaStream_t stream)
{
    dim3 grid((count + blockSize - 1) / blockSize);
    dim3 block(blockSize);
    vanity_init<<<grid, block, 0, stream>>>(
        d_precomp, d_centers, d_result, count,
        seed.s[0], seed.s[1], seed.s[2], seed.s[3],
        pubX[0], pubX[1], pubX[2], pubX[3],
        pubY[0], pubY[1], pubY[2], pubY[3]);
}

void launchStep(
    Coin coin,
    bool btcChecksum,
    uint64_t* d_centers,
    Result* d_result,
    uint32_t count,
    uint32_t steps,
    uint64_t stepBase,
    uint32_t blockSize,
    cudaStream_t stream)
{
    dim3 grid((count + blockSize - 1) / blockSize);
    dim3 block(blockSize);
    if (isB58v(coin) && coin != Coin::TRX) {          // LTC, DOGE and the other hash160 clones
        if (btcChecksum) vanity_step_b58v_cs<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
        else             vanity_step_b58v<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
    } else if (coin == Coin::TRX) {
        if (btcChecksum) vanity_step_trx_cs<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
        else             vanity_step_trx<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
    } else if (coin == Coin::NPUB) {
        if (btcChecksum) vanity_step_npub_cs<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
        else             vanity_step_npub<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
    } else if (coin == Coin::BTC && btcChecksum)
        vanity_step_btc_cs<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
    else if (coin == Coin::BTC)
        vanity_step_btc<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
    else if (coin == Coin::BC1Q && btcChecksum)
        vanity_step_bc1q_cs<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
    else if (coin == Coin::BC1Q)
        vanity_step_bc1q<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
    else
        vanity_step_eth<<<grid, block, 0, stream>>>(d_centers, d_result, count, steps, stepBase);
}

static const void* stepKernel(Coin coin, bool btcChecksum)
{
    if (coin == Coin::ETH) return (const void*)vanity_step_eth;
    if (coin == Coin::NPUB) return btcChecksum ? (const void*)vanity_step_npub_cs : (const void*)vanity_step_npub;
    if (coin == Coin::BC1Q) return btcChecksum ? (const void*)vanity_step_bc1q_cs : (const void*)vanity_step_bc1q;
    if (isB58v(coin) && coin != Coin::TRX)
        return btcChecksum ? (const void*)vanity_step_b58v_cs : (const void*)vanity_step_b58v;
    if (coin == Coin::TRX)
        return btcChecksum ? (const void*)vanity_step_trx_cs : (const void*)vanity_step_trx;
    return btcChecksum ? (const void*)vanity_step_btc_cs : (const void*)vanity_step_btc;
}

uint32_t stepMaxBlockSize(Coin coin, bool btcChecksum)
{
    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, stepKernel(coin, btcChecksum));
    return (uint32_t)attr.maxThreadsPerBlock & ~31u;   // whole warps
}

int stepBlocksPerSM(Coin coin, bool btcChecksum, uint32_t blockSize)
{
    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, stepKernel(coin, btcChecksum), (int)blockSize, 0);
    return blocks;
}

#ifdef VANITY_DEBUG_HITS
#include <cstdio>
static DebugHit* g_dbgHitsDev = nullptr;

void debugHitsInit(unsigned long long cap) {
    cudaMalloc(&g_dbgHitsDev, cap * sizeof(DebugHit));
    unsigned long long zero = 0;
    cudaMemcpyToSymbol(d_dbgHits, &g_dbgHitsDev, sizeof(g_dbgHitsDev));
    cudaMemcpyToSymbol(d_dbgCount, &zero, sizeof(zero));
    cudaMemcpyToSymbol(d_dbgCap, &cap, sizeof(cap));
}

void debugHitsDump(const char* path, const uint64_t seed[4], unsigned long long totalHashes) {
    cudaDeviceSynchronize();
    unsigned long long count = 0, cap = 0;
    cudaMemcpyFromSymbol(&count, d_dbgCount, sizeof(count));
    cudaMemcpyFromSymbol(&cap, d_dbgCap, sizeof(cap));
    unsigned long long n = count < cap ? count : cap;
    DebugHit* h = new DebugHit[n ? n : 1];
    cudaMemcpy(h, g_dbgHitsDev, n * sizeof(DebugHit), cudaMemcpyDeviceToHost);
    FILE* f = fopen(path, "w");
    fprintf(f, "seed %016llx%016llx%016llx%016llx\n", (unsigned long long)seed[3],
            (unsigned long long)seed[2], (unsigned long long)seed[1], (unsigned long long)seed[0]);
    fprintf(f, "group_half %d\ntotal %llu\ncount %llu\nstored %llu\n", VANITY_GROUP_HALF, totalHashes, count, n);
    for (unsigned long long k = 0; k < n; ++k) {
        fprintf(f, "%u %llu %u ", h[k].id, (unsigned long long)h[k].offset, h[k].phi);
        for (int i = 0; i < 20; ++i) fprintf(f, "%02x", h[k].hash[i]);
        fputc('\n', f);
    }
    fclose(f);
    delete[] h;
    fprintf(stderr, "debug: %llu hits (%llu stored) written to %s\n", count, n, path);
}
#endif
