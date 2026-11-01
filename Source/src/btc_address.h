// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 zeroxbee
#pragma once
#include <cstdint>
#include <cstring>
#include <string>

// Host-side Base58Check encoder for P2PKH (version byte 0x00).
// Returns the Bitcoin address (usually 34 chars, sometimes 33) from hash160.

static inline void btc_sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
    static const uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    auto rotr = [](uint32_t x, int n){ return (x >> n) | (x << (32-n)); };

    uint32_t h0=0x6a09e667,h1=0xbb67ae85,h2=0x3c6ef372,h3=0xa54ff53a;
    uint32_t h4=0x510e527f,h5=0x9b05688c,h6=0x1f83d9ab,h7=0x5be0cd19;

    uint8_t block[128] = {};
    for (size_t i = 0; i < len; i++) block[i] = data[i];
    block[len] = 0x80;
    const uint64_t bits = (uint64_t)len * 8;
    int nblocks = ((len + 1 + 8) <= 64) ? 1 : 2;
    int last = nblocks * 64 - 8;
    for (int i = 0; i < 8; i++) block[last + i] = (uint8_t)(bits >> (56 - i*8));

    for (int b = 0; b < nblocks; b++) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            int j = b*64 + i*4;
            w[i] = ((uint32_t)block[j]<<24)|((uint32_t)block[j+1]<<16)|
                   ((uint32_t)block[j+2]<<8)|(uint32_t)block[j+3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16]+s0+w[i-7]+s1;
        }
        uint32_t a=h0,bb=h1,c=h2,d=h3,e=h4,f=h5,g=h6,hh=h7;
        for (int i = 0; i < 64; i++) {
            uint32_t S1=rotr(e,6)^rotr(e,11)^rotr(e,25);
            uint32_t ch=(e&f)^(~e&g);
            uint32_t t1=hh+S1+ch+K[i]+w[i];
            uint32_t S0=rotr(a,2)^rotr(a,13)^rotr(a,22);
            uint32_t maj=(a&bb)^(a&c)^(bb&c);
            uint32_t t2=S0+maj;
            hh=g;g=f;f=e;e=d+t1;d=c;c=bb;bb=a;a=t1+t2;
        }
        h0+=a;h1+=bb;h2+=c;h3+=d;h4+=e;h5+=f;h6+=g;h7+=hh;
    }
    uint32_t hv[8]={h0,h1,h2,h3,h4,h5,h6,h7};
    for (int i = 0; i < 8; i++) {
        out[i*4+0]=(uint8_t)(hv[i]>>24); out[i*4+1]=(uint8_t)(hv[i]>>16);
        out[i*4+2]=(uint8_t)(hv[i]>>8);  out[i*4+3]=(uint8_t)(hv[i]);
    }
}

// version: 0x00 for BTC P2PKH; Litecoin 0x30, Dogecoin 0x1E, Tron 0x41.
static inline std::string btc_base58check(const uint8_t hash160[20], uint8_t version = 0x00) {
    static const char* B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

    // payload = 0x00 || hash160
    uint8_t payload[25];
    payload[0] = version;
    memcpy(payload + 1, hash160, 20);

    // checksum = SHA256(SHA256(payload))[0:4]
    uint8_t h1[32], h2[32];
    btc_sha256(payload, 21, h1);
    btc_sha256(h1, 32, h2);
    memcpy(payload + 21, h2, 4);

    // Base58 encode 25 bytes as big integer
    // Use 7 x uint32_t (224 bits) to hold 200-bit value
    uint32_t n[7] = {};
    for (int i = 0; i < 25; i++) {
        uint64_t carry = payload[i];
        for (int j = 6; j >= 0; j--) {
            uint64_t cur = (uint64_t)n[j] * 256 + carry;
            n[j] = (uint32_t)(cur & 0xFFFFFFFF);
            carry = cur >> 32;
        }
    }

    int digits[34];                       // 34 Base58 digits, most significant first
    for (int i = 33; i >= 0; i--) {
        uint64_t rem = 0;
        for (int j = 0; j < 7; j++) {
            uint64_t cur = (rem << 32) | n[j];
            n[j] = (uint32_t)(cur / 58);
            rem = cur % 58;
        }
        digits[i] = (int)rem;
    }

    // Base58Check: one '1' per leading zero byte, then the digits without
    // leading zeros. Usually 34 chars; ~4% of addresses are 33 or shorter.
    int zeroBytes = 0;
    while (zeroBytes < 25 && payload[zeroBytes] == 0) ++zeroBytes;
    int first = 0;
    while (first < 34 && digits[first] == 0) ++first;
    std::string result(zeroBytes, '1');
    for (int i = first; i < 34; i++) result += B58[digits[i]];
    return result;
}
