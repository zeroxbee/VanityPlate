// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
// ============================================================================
// VanityPlate: Bitcoin (P2PKH, compressed) device code, included by kernels.cu.
// hash160 = RIPEMD160(SHA256(02/03 || x)), Base58 scoring, prefix gate.
// ============================================================================
#pragma once

// BTC-only scoring constants (the shared d_scoreData1/2, d_scoreMax and
// d_scoreEnabled live in kernels.cu).
__constant__ uint8_t d_p1_lo;             // hash160[0] lower bound for position-1 filter
__constant__ uint8_t d_p1_hi;             // hash160[0] upper bound (0,255 = accept all)
__constant__ uint8_t d_lastIter;          // highest div58 iter index needed (0..32).
                                          // Iter i produces address index 33-i, so
                                          // lastIter = 33 - smallest_fixed_address_index.
                                          // End-patterns: small (~8). Start-patterns: 32.

// Prefix gate (prefix patterns only, computed by the dispatcher): an address
// whose first gate chars match the pattern (either case) has the top 64 bits
// of its hash160 inside one of these inclusive ranges (bounds rounded outward,
// so no match is ever rejected). Everything outside skips Base58 entirely.
__constant__ uint64_t d_gateLo[VANITY_MAX_GATE];
__constant__ uint64_t d_gateHi[VANITY_MAX_GATE];
__constant__ uint32_t d_gateCount;
__constant__ uint8_t  d_prefixLen;        // k: fixed chars at positions 1..k; 0 = not a prefix pattern

// Base58 alphabet in __constant__ memory
__constant__ char d_b58chars[59] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

// Same, with the compressed-key parity given directly: one x serves both a
// point (parity of y) and its negation (opposite parity, since -y = p - y).
__device__ __forceinline__ void hash160_btc_xpar(
    const FieldElement* x, uint32_t odd, uint8_t addr[20])
{
    uint8_t pubkey[33];
    pubkey[0] = odd ? 0x03 : 0x02;
    #pragma unroll
    for (int b = 0; b < 8; b++) pubkey[1  + b] = (uint8_t)(x->limbs[3] >> (56 - b*8));
    #pragma unroll
    for (int b = 0; b < 8; b++) pubkey[9  + b] = (uint8_t)(x->limbs[2] >> (56 - b*8));
    #pragma unroll
    for (int b = 0; b < 8; b++) pubkey[17 + b] = (uint8_t)(x->limbs[1] >> (56 - b*8));
    #pragma unroll
    for (int b = 0; b < 8; b++) pubkey[25 + b] = (uint8_t)(x->limbs[0] >> (56 - b*8));
    secp256k1::cuda::hash160_pubkey(pubkey, 33, addr);
}

// ============================================================================
// Base58Check encoding for BTC P2PKH — used in scoring hot path.
// Encodes hash160 → "1" + 33-char Base58 = 34 chars total.
// ============================================================================

// Divide 6×uint32 big-endian bignum by 58, return remainder.
__device__ __forceinline__ uint32_t bignum6_div58(uint32_t n[6]) {
    uint64_t carry = 0;
    for (int i = 0; i < 6; i++) {
        uint64_t cur = (carry << 32) | (uint64_t)n[i];
        n[i] = (uint32_t)(cur / 58);
        carry = cur % 58;
    }
    return (uint32_t)carry;
}

// ============================================================================
// Base58Check checksum, for patterns that need it (the CS kernel variant).
// The fast scoring encodes V = hash160 || 00000000, but the real address
// encodes V = hash160 || checksum, checksum = the first 4 bytes of
// SHA256(SHA256(0x00 || hash160)). Adding the checksum (< 2^32) changes the
// last 6 Base58 digits (address positions 28-33) and carries into position 27
// ~5.6% of the time, 26 ~0.1%, 25 ~0.002% (and so on, x1/58 per position).
// Patterns that fix any position >= 26 run a separate compiled step kernel
// with the real checksum (BtcCoinT<true>, chosen by the host); all other
// patterns use the kernel without this code, unchanged. Below position 26
// the rare carry only costs a hit now and then (every reported address is
// re-derived and checked anyway). Cost: two SHA-256 blocks per scored hash.
// ============================================================================

#define B58C_ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

// One SHA-256 compression of a single padded block w[16] starting from the IV;
// the resulting hash words go to st[8].
__device__ __forceinline__ void sha256_block_iv(uint32_t w[16], uint32_t st[8]) {
    uint32_t a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    uint32_t e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        if (i >= 16) {
            const uint32_t w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
            w[i & 15] += (B58C_ROTR(w15, 7) ^ B58C_ROTR(w15, 18) ^ (w15 >> 3))
                       + w[(i - 7) & 15]
                       + (B58C_ROTR(w2, 17) ^ B58C_ROTR(w2, 19) ^ (w2 >> 10));
        }
        const uint32_t t1 = h + (B58C_ROTR(e, 6) ^ B58C_ROTR(e, 11) ^ B58C_ROTR(e, 25))
                          + ((e & f) ^ (~e & g)) + secp256k1::cuda::sha256_K[i] + w[i & 15];
        const uint32_t t2 = (B58C_ROTR(a, 2) ^ B58C_ROTR(a, 13) ^ B58C_ROTR(a, 22))
                          + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] = a + 0x6a09e667U; st[1] = b + 0xbb67ae85U; st[2] = c + 0x3c6ef372U; st[3] = d + 0xa54ff53aU;
    st[4] = e + 0x510e527fU; st[5] = f + 0x9b05688cU; st[6] = g + 0x1f83d9abU; st[7] = h + 0x5be0cd19U;
}

#undef B58C_ROTR

// The real checksum as the big-endian word for n[5]; n[0..4] = hash160 as
// big-endian words (as loaded by the scoring functions).
__device__ __forceinline__ uint32_t b58check_checksum(const uint32_t n[6]) {
    uint32_t w[16], st[8];
    // Block 1: 0x00 || hash160 (21 bytes), 0x80 padding, length 168 bits.
    w[0] = n[0] >> 8;
    w[1] = (n[0] << 24) | (n[1] >> 8);
    w[2] = (n[1] << 24) | (n[2] >> 8);
    w[3] = (n[2] << 24) | (n[3] >> 8);
    w[4] = (n[3] << 24) | (n[4] >> 8);
    w[5] = (n[4] << 24) | 0x00800000U;
    #pragma unroll
    for (int i = 6; i < 15; ++i) w[i] = 0;
    w[15] = 21 * 8;
    sha256_block_iv(w, st);
    // Block 2: the 32-byte digest, 0x80 padding, length 256 bits.
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = st[i];
    w[8] = 0x80000000U;
    #pragma unroll
    for (int i = 9; i < 15; ++i) w[i] = 0;
    w[15] = 32 * 8;
    sha256_block_iv(w, st);
    return st[0];
}

// ============================================================================
// Checksum pre-filter (CS kernels, patterns fixing position 27, the 7th char
// from the end). The address number is V = V0 + c, V0 = the same number with
// checksum 0, c < 2^32 < 58^6. So floor(V / 58^6) = floor(V0 / 58^6) + 0 or 1:
// the real digit at position 27 is V0's digit d there, or d + 1 (mod 58). If
// neither is the pattern's char (either case), the real address can't match
// and the two SHA-256 blocks are skipped. ~2 in 58 hashes pass (~4 in 58 when
// that char is a letter with both cases in Base58). The hashes that pass go
// through the per-warp queue below, so the checksums run 32 at a time.
// A skipped hash could have scored at most b58_tail_score (the position-0 char
// plus positions 28-33, the scoring stops at its first mismatch), so the
// filter only runs once the score to beat is at least that: in the frontend
// from the start (it raises the floor, see Dispatcher::scoreFloor), in engine
// mode once such a partial match has been reported.
// Shared with coin_b58v.cuh (W = 7 words: version || hash20 || checksum).
// ============================================================================

// n /= D (n = W big-endian words), returns the remainder. D < 2^32.
template <int W, uint32_t D>
__device__ __forceinline__ uint32_t bignum_divc(uint32_t n[W]) {
    uint64_t carry = 0;
    #pragma unroll
    for (int i = 0; i < W; i++) {
        const uint64_t cur = (carry << 32) | (uint64_t)n[i];
        n[i] = (uint32_t)(cur / D);
        carry = cur % D;
    }
    return (uint32_t)carry;
}

// Base58 digit of an alphabet char; -1 for anything else (0 = no char).
// Plain arithmetic: indexing d_b58chars per thread would serialize on the
// constant cache.
__device__ __forceinline__ int b58_digit_of(uint32_t c) {
    if (c >= '1' && c <= '9') return (int)c - '1';
    if (c >= 'A' && c <= 'H') return (int)c - 'A' + 9;
    if (c >= 'J' && c <= 'N') return (int)c - 'J' + 17;
    if (c >= 'P' && c <= 'Z') return (int)c - 'P' + 22;
    if (c >= 'a' && c <= 'k') return (int)c - 'a' + 33;
    if (c >= 'm' && c <= 'z') return (int)c - 'm' + 44;
    return -1;
}

// The highest score a hash rejected at position 27 could still reach.
__device__ __forceinline__ int b58_tail_score(int bonus) {
    int s = bonus;
    #pragma unroll
    for (int p = 28; p < 34; ++p) s += (d_scoreData1[p] != 0) ? 1 : 0;
    return s;
}

// Uniform: the pattern fixes position 27 and skipped hashes can't be records.
__device__ __forceinline__ bool b58_prefilter_on(int bonus) {
    return d_scoreData1[27] != 0 && (int)d_scoreMax >= b58_tail_score(bonus);
}

// false = the real address (any checksum) can't have the pattern's position-27 char.
template <int W>
__device__ __forceinline__ bool b58_pos27_possible(const uint32_t v0[W]) {
    uint32_t n[W];
    #pragma unroll
    for (int i = 0; i < W; ++i) n[i] = v0[i];
    bignum_divc<W, 656356768u>(n);                     // / 58^5: positions 29-33
    bignum_divc<W, 58u>(n);                            // position 28
    const int d = (int)bignum_divc<W, 58u>(n);         // position 27, checksum 0
    const int w1 = b58_digit_of(d_scoreData1[27]), w2 = b58_digit_of(d_scoreData2[27]);
    const int d1 = (d == 57) ? 0 : d + 1;              // + the checksum's carry
    return d == w1 || d == w2 || d1 == w1 || d1 == w2;
}

// ============================================================================
// Per-warp checksum queue (CS kernels, with the pre-filter on).
// A warp runs its 32 lanes together: if any lane of it needed the checksum
// right away, all 32 would wait for its two SHA-256 blocks, and with ~7% of
// hashes passing the filter that's ~90% of warps. Instead the passing hashes
// are queued in shared memory; when 32 have gathered, every lane takes one and
// they're checksummed and scored together. What's left at the end of the
// launch is flushed (Coin::finish). The queue only holds public data: the
// hash, the variant, the key offset and the lane that found it.
// All of this runs warp-uniform (every lane calls it, from the step kernel's
// uniform loops); the CS kernels' blocks are at most 512 threads (the
// __launch_bounds__ of the BTC / LTC / DOGE kernels; Tron's 168 registers
// allow 384), so 16 warp queues cover a block: 16 KB of shared memory.
// ============================================================================
#define VANITY_CSQ_WARPS 16
__shared__ uint32_t s_csq[8][VANITY_CSQ_WARPS][32];   // [word][warp][slot]: hash 0-4, lane | variant << 5, offset lo, hi
__shared__ uint32_t s_csn[VANITY_CSQ_WARPS];          // entries queued per warp

__device__ __forceinline__ void csq_begin() {
    if ((threadIdx.x & 31) == 0) s_csn[threadIdx.x >> 5] = 0;
    __syncwarp();
}

// Lanes 0..n-1 each score one queued entry (S::score: checksum, Base58, record).
template <class S>
__device__ __forceinline__ void csq_run(uint32_t n, uint32_t id, Result* __restrict__ result) {
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __syncwarp();
    if (lane < n) {
        uint8_t h[20];
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const uint32_t v = s_csq[k][w][lane];
            h[4*k] = (uint8_t)(v >> 24); h[4*k + 1] = (uint8_t)(v >> 16);
            h[4*k + 2] = (uint8_t)(v >> 8); h[4*k + 3] = (uint8_t)v;
        }
        const uint32_t meta = s_csq[5][w][lane];
        const uint64_t offset = (uint64_t)s_csq[6][w][lane] | ((uint64_t)s_csq[7][w][lane] << 32);
        S::score(h, meta >> 5, id - lane + (meta & 31), offset, result);   // id of the lane that found it
    }
    __syncwarp();
}

// Every lane calls this; cand = this lane's hash passed the pre-filter.
template <class S>
__device__ __forceinline__ void csq_push(bool cand, const uint32_t hw[5], uint32_t variant,
                                         uint64_t offset, uint32_t id, Result* __restrict__ result) {
    const uint32_t m = __ballot_sync(0xffffffffu, cand);
    if (m == 0) return;
    const uint32_t lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    uint32_t n = s_csn[w];
    if (n + __popc(m) > 32) { csq_run<S>(n, id, result); n = 0; }   // no room: run what's queued
    if (cand) {
        const uint32_t slot = n + __popc(m & ((1u << lane) - 1));
        #pragma unroll
        for (int k = 0; k < 5; ++k) s_csq[k][w][slot] = hw[k];
        s_csq[5][w][slot] = lane | (variant << 5);
        s_csq[6][w][slot] = (uint32_t)offset;
        s_csq[7][w][slot] = (uint32_t)(offset >> 32);
    }
    n += __popc(m);
    if (n == 32) { csq_run<S>(32, id, result); n = 0; }
    __syncwarp();
    if (lane == 0) s_csn[w] = n;
    __syncwarp();
}

template <class S>
__device__ __forceinline__ void csq_finish(uint32_t id, Result* __restrict__ result) {
    const uint32_t n = s_csn[threadIdx.x >> 5];
    if (n) csq_run<S>(n, id, result);
}

// ============================================================================
// Early-exit Base58 score check.
//
// Instead of encoding all 33 digits then scoring, we iterate div58 LSB->MSB
// and check each fixed-position digit *as it's produced*. On the first
// mismatch on a fixed position we abort — for end-patterns this lets ~98% of
// threads exit after 1-2 iterations instead of 33 full iterations.
//
// d_lastIter is the highest iter index we need (computed host-side from the
// pattern: 33 - smallest_fixed_address_index). End-patterns: ~8. Mid-patterns:
// 20-25. Start-patterns: 32.
//
// Records score (count of matched fixed positions, including position 0 if
// fixed) into result[score] if it beats the current d_scoreMax.
// ============================================================================
template <bool CS>
__device__ __forceinline__ void score_and_record_b58(
    const uint8_t hash160[20],
    uint32_t variant,
    uint32_t id,
    uint64_t offset,
    Result* __restrict__ result)
{
    // Load hash160 as a 6-word big-endian bignum (1 spare word for div58 headroom)
    uint32_t n[6];
    n[0] = ((uint32_t)hash160[0]  << 24) | ((uint32_t)hash160[1]  << 16) |
           ((uint32_t)hash160[2]  <<  8) |  (uint32_t)hash160[3];
    n[1] = ((uint32_t)hash160[4]  << 24) | ((uint32_t)hash160[5]  << 16) |
           ((uint32_t)hash160[6]  <<  8) |  (uint32_t)hash160[7];
    n[2] = ((uint32_t)hash160[8]  << 24) | ((uint32_t)hash160[9]  << 16) |
           ((uint32_t)hash160[10] <<  8) |  (uint32_t)hash160[11];
    n[3] = ((uint32_t)hash160[12] << 24) | ((uint32_t)hash160[13] << 16) |
           ((uint32_t)hash160[14] <<  8) |  (uint32_t)hash160[15];
    n[4] = ((uint32_t)hash160[16] << 24) | ((uint32_t)hash160[17] << 16) |
           ((uint32_t)hash160[18] <<  8) |  (uint32_t)hash160[19];
    n[5] = 0;
    if (CS) n[5] = b58check_checksum(n);   // patterns reaching the last positions

    // Address position 0 of P2PKH is always '1'. If the pattern fixes it as
    // '1', that counts toward score. Wildcard ('X') doesn't add.
    int score = (d_scoreData1[0] == (uint8_t)'1') ? 1 : 0;

    // Iterate div58 producing digits LSB -> MSB. Address position 33-i
    // corresponds to iter i. Skip wildcards; on first fixed-pos mismatch,
    // abort -- we cannot reach a higher score than what's already accumulated.
    // Case-insensitive: accept either d_scoreData1[i] (primary) or
    // d_scoreData2[i] (alt case, set host-side; 0 if no case pair exists).
    // The trick: d_b58chars[digit] is always a non-zero Base58 char, so
    // comparing against want2=0 will never spuriously match.
    const int lastIter = (int)d_lastIter;
    for (int i = 0; i <= lastIter; ++i) {
        uint8_t digit = (uint8_t)bignum6_div58(n);
        int addr_pos = 33 - i;
        uint8_t want1 = d_scoreData1[addr_pos];
        if (want1 != 0) {
            char c = d_b58chars[digit];
            uint8_t want2 = d_scoreData2[addr_pos];
            if (c == (char)want1 || c == (char)want2) {
                ++score;
            } else {
                break;
            }
        }
    }

    // btc_address_is_34: the fast encoding is only the real address when it's
    // 34 chars (see btc_addr_len.h); checked here, on the rare record path.
    if (score > 0 && score > (int)d_scoreMax && btc_address_is_34(hash160)) {
        uint32_t prev = atomicAdd(&result[score].found, 1u);
        if (prev == 0) {
            result[score].foundId  = id;
            result[score].variant  = variant;
            result[score].offset   = offset;
            #pragma unroll
            for (int i = 0; i < 20; ++i)
                result[score].foundHash[i] = hash160[i];
        }
    }
}

// ============================================================================
// Prefix patterns: gate + prefix-first score
// prefix_gate: 64-bit range compares on the top of hash160 (uniform constant
// reads), replacing the position-1 pre-filter + Base58 for prefix patterns.
// score_prefix_b58 runs only for the rare hashes inside the gate: '1' (if
// fixed) plus the leading pattern chars matched, either case, up to the first
// mismatch — counted from the START of the pattern.
// ============================================================================
__device__ __forceinline__ bool prefix_gate(const uint8_t h[20]) {
    uint64_t top = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) top = (top << 8) | h[i];
    const uint32_t n = d_gateCount;
    for (uint32_t r = 0; r < n; ++r)
        if (top >= d_gateLo[r] && top <= d_gateHi[r]) return true;
    return false;
}

// Inlined on purpose: as a __noinline__ call, the ABI made hash_and_score
// keep its live state in extra registers around the call site (vanity_step
// went from 119 to 152 registers, or 128 with 324 B of spills when capped).
// Inlined with the loops left rolled, vanity_step needs 115.
template <bool CS>
__device__ __forceinline__ void score_prefix_b58(
    const uint8_t hash160[20], uint32_t variant, uint32_t id, uint64_t offset,
    Result* __restrict__ result)
{
    uint32_t n[6];
    #pragma unroll
    for (int w = 0; w < 5; ++w)
        n[w] = ((uint32_t)hash160[4*w] << 24) | ((uint32_t)hash160[4*w + 1] << 16) |
               ((uint32_t)hash160[4*w + 2] << 8) | (uint32_t)hash160[4*w + 3];
    n[5] = 0;
    if (CS) n[5] = b58check_checksum(n);   // only for a 26+ char prefix

    // Rare path (~1 in 20k hashes): kept as a real loop so it doesn't raise
    // vanity_step's register count (an unrolled version took it from 119 to
    // 170 registers, halving occupancy for every pattern).
    uint8_t digits[34];                   // digits[pos] = Base58 digit at address position pos
    #pragma unroll 1
    for (int i = 0; i < 33; ++i)
        digits[33 - i] = (uint8_t)bignum6_div58(n);

    int score = (d_scoreData1[0] == (uint8_t)'1') ? 1 : 0;
    const int k = (int)d_prefixLen;
    #pragma unroll 1
    for (int pos = 1; pos <= k; ++pos) {
        const char c = d_b58chars[digits[pos]];
        if (c == (char)d_scoreData1[pos] || c == (char)d_scoreData2[pos]) ++score;
        else break;
    }

    // btc_address_is_34: the fast encoding is only the real address when it's
    // 34 chars (see btc_addr_len.h); checked here, on the rare record path.
    if (score > 0 && score > (int)d_scoreMax && btc_address_is_34(hash160)) {
        uint32_t prev = atomicAdd(&result[score].found, 1u);
        if (prev == 0) {
            result[score].foundId  = id;
            result[score].variant  = variant;
            result[score].offset   = offset;
            for (int i = 0; i < 20; ++i)
                result[score].foundHash[i] = hash160[i];
        }
    }
}

// A queued hash (passed the pre-filter): checksum and score it as usual.
struct BtcCsScorer {
    static __device__ __forceinline__ void score(const uint8_t h[20], uint32_t variant, uint32_t id,
                                                 uint64_t offset, Result* __restrict__ result)
    { score_and_record_b58<true>(h, variant, id, offset, result); }
};

// ============================================================================
// Device helper: hash + score one EC point (6 addresses)
// Hashes the 6 addresses sharing this point's EC work as compressed P2PKH:
//   variant 0: P = (x, y)    1: phi(P) = (beta*x, y)    2: phi^2(P) = (beta^2*x, y)
//   variant 3..5: their negations (x, -y): only the 02/03 prefix flips.
// offset = the point's key offset within thread id (see printResult).
// The loops are deliberately not unrolled: one copy of hash160 serves all six,
// and __noinline__ keeps a single copy for the step kernel's two call sites.
// ============================================================================
template <bool CS>
__device__ __noinline__ void hash_and_score_btc(
    const FieldElement x, const FieldElement y,
    uint64_t offset, uint32_t id, Result* __restrict__ result)
{
    const uint32_t odd = (uint32_t)(y.limbs[0] & 1);
    uint32_t sink = 0;
    FieldElement xm = x;
    // Checksum patterns with the pre-filter on (uniform): filter, then queue.
    const bool queued = CS && b58_prefilter_on(d_scoreData1[0] == (uint8_t)'1' ? 1 : 0);
    #pragma unroll 1
    for (uint32_t m = 0; m < 3; ++m) {
        if (m == 1)      field_mul(&x, &d_beta, &xm);
        else if (m == 2) field_mul(&x, &d_beta2, &xm);
        #pragma unroll 1
        for (uint32_t neg = 0; neg < 2; ++neg) {
            uint8_t out[20];
            hash160_btc_xpar(&xm, odd ^ neg, out);
            const uint32_t variant = m + 3 * neg;
#ifdef VANITY_DEBUG_HITS
            debug_hit(out, variant, id, offset);
#endif
            sink ^= (uint32_t)out[0] | ((uint32_t)out[1] << 8) | ((uint32_t)out[2] << 16) | ((uint32_t)out[3] << 24);
            if (d_scoreEnabled) {
                if (d_prefixLen) {
                    // Prefix pattern: a few 64-bit range compares instead of Base58.
                    if (prefix_gate(out)) score_prefix_b58<CS>(out, variant, id, offset, result);
                } else if (CS && queued) {
                    uint32_t n[6];
                    #pragma unroll
                    for (int k = 0; k < 5; ++k)
                        n[k] = ((uint32_t)out[4*k] << 24) | ((uint32_t)out[4*k + 1] << 16) |
                               ((uint32_t)out[4*k + 2] << 8) | (uint32_t)out[4*k + 3];
                    n[5] = 0;
                    const bool cand = !(out[0] < d_p1_lo || out[0] > d_p1_hi) && b58_pos27_possible<6>(n);
                    csq_push<BtcCsScorer>(cand, n, variant, offset, id, result);
                } else if (!(out[0] < d_p1_lo || out[0] > d_p1_hi)) {
                    // Other patterns: position-1 pre-filter, then early-exit Base58.
                    score_and_record_b58<CS>(out, variant, id, offset, result);
                }
            }
        }
    }

    // Benchmark-mode guard: in -0 mode no hash is ever scored, and the
    // compiler may then skip computing them. Folding every hash into `sink`
    // and storing it under a condition the compiler can't rule out keeps the
    // work real. The condition never holds in practice (d_scoreMax <= 40).
    if (sink == 0xFFFFFFFFu && d_scoreMax == 0xFF) result[0].offset = sink;
}

// CS = score with the real Base58Check checksum (patterns fixing a position >= 26).
template <bool CS>
struct BtcCoinT {
    static __device__ __forceinline__ void hash_and_score(
        const FieldElement& x, const FieldElement& y,
        uint64_t offset, uint32_t id, Result* __restrict__ result)
    { hash_and_score_btc<CS>(x, y, offset, id, result); }
    // Start / end of a step launch: the checksum queue (CS only).
    static __device__ __forceinline__ void begin() { if (CS) csq_begin(); }
    static __device__ __forceinline__ void finish(uint32_t id, Result* __restrict__ result)
    { if (CS) csq_finish<BtcCsScorer>(id, result); }
};
using BtcCoin = BtcCoinT<false>;
using BtcChecksumCoin = BtcCoinT<true>;
