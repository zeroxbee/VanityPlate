# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 zeroxbee
"""verify.py: check a VanityPlate key on your own, with nothing but Python.

VanityPlate checks every key it prints with its own independent code. This
script is a second, separate check you can read in a few minutes and run
anywhere: standard library only, all the math in this one file.

  python verify.py <coin> <key> [-hrp osmo] [-address <expected address>]
      Derive the address (and the other import formats) from a private key.
      <key>: btc / bc1q / ltc / ltc1q / doge / dash / dgb / rvn / ppc / rdd:
                  hex or WIF (p2wpkh:WIF too)
             eth / trx / atom: hex
             npub: the nsec (nsec1...) or hex
             xmr: the secret spend key, as wallets show it (64 hex); for an end
                  pattern also -view <secret view key> (searched on its own)
             sol: the seed (64 hex), the Phantom private key, or the keypair JSON
             xlm: the secret key S... (or the seed hex)
             algo: the 25 words (in quotes) (or the seed hex)
             egld: a PEM file (or the seed hex)
             onion: the key folder VanityPlate wrote (or its hs_ed25519_secret_key);
                    also checks hs_ed25519_public_key and hostname when they're there

  python verify.py combine <coin> <your secret> <offset> [variant] [-hrp ...] [-address ...]
      Bring-your-own-public-key results (vanityplate -pubkey): your secret +
      the offset the search printed = the private key of the vanity address.
      secp256k1 coins: secret in hex or WIF, the variant the search printed
      (npub: hex or nsec).
      xmr: your secret spend key; prints the new spend key, view key, address
           (end patterns: -view <the view key the search printed>).

With -address, it says MATCH or NO MATCH (exit code 0 / 1).
"""
import base64, hashlib, json, os, sys

PURE = os.environ.get("VERIFY_PURE") == "1"    # tests: use this file's own hashes, not hashlib's

# ---------------------------------------------------------------- secp256k1 (SEC 2)
P = 2**256 - 2**32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
G = (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
     0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)
LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72   # lambda^3 = 1 (mod n)


def ec_add(a, b):                       # affine, None = infinity
    if a is None: return b
    if b is None: return a
    if a[0] == b[0]:
        if (a[1] + b[1]) % P == 0: return None
        lam = 3 * a[0] * a[0] * pow(2 * a[1], -1, P) % P
    else:
        lam = (b[1] - a[1]) * pow(b[0] - a[0], -1, P) % P
    x = (lam * lam - a[0] - b[0]) % P
    return x, (lam * (a[0] - x) - a[1]) % P


def ec_mul(k, pt=G):
    r = None
    while k:
        if k & 1: r = ec_add(r, pt)
        pt = ec_add(pt, pt); k >>= 1
    return r


def compressed(pt): return bytes([2 + (pt[1] & 1)]) + pt[0].to_bytes(32, "big")


# ---------------------------------------------------------------- ed25519 (RFC 8032)
EP = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493
D = -121665 * pow(121666, -1, EP) % EP
BY = 4 * pow(5, -1, EP) % EP
BX = 0x216936D3CD6E53FEC0A4E231FDD6DC5C692CC7609525A7B2C9562D608F25D51A    # x of B (even)


def ed_add(p, q):                       # extended coordinates, complete (doubles too)
    X1, Y1, Z1, T1 = p; X2, Y2, Z2, T2 = q
    A = (Y1 - X1) * (Y2 - X2) % EP; B = (Y1 + X1) * (Y2 + X2) % EP
    C = T1 * 2 * D * T2 % EP; Dd = Z1 * 2 * Z2 % EP
    E, F, Gg, H = B - A, Dd - C, Dd + C, B + A
    return E * F % EP, Gg * H % EP, F * Gg % EP, E * H % EP


def ed_mul(k):
    r, pt = (0, 1, 1, 0), (BX, BY, 1, BX * BY % EP)
    while k:
        if k & 1: r = ed_add(r, pt)
        pt = ed_add(pt, pt); k >>= 1
    zi = pow(r[2], EP - 2, EP)
    x, y = r[0] * zi % EP, r[1] * zi % EP
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def seed_pubkey(seed):                  # a = clamp(SHA-512(seed)[:32]), A = a * B
    h = bytearray(hashlib.sha512(seed).digest()[:32])
    h[0] &= 248; h[31] &= 127; h[31] |= 64
    return ed_mul(int.from_bytes(h, "little"))


# ---------------------------------------------------------------- hashes
def keccak256(data, pad=0x01):          # Keccak with 0x01 padding (Ethereum, Monero); pad 0x06 = SHA3-256
    RC = [0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000, 0x000000000000808B,
          0x0000000080000001, 0x8000000080008081, 0x8000000000008009, 0x000000000000008A, 0x0000000000000088,
          0x0000000080008009, 0x000000008000000A, 0x000000008000808B, 0x800000000000008B, 0x8000000000008089,
          0x8000000000008003, 0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
          0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008]
    ROT = [0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14]
    M = 2**64 - 1
    rol = lambda v, n: ((v << n) | (v >> (64 - n))) & M if n else v
    msg = bytearray(data) + bytes([pad])
    while len(msg) % 136: msg += b"\x00"
    msg[-1] |= 0x80
    A = [0] * 25
    for off in range(0, len(msg), 136):
        for i in range(17): A[i] ^= int.from_bytes(msg[off + 8 * i: off + 8 * i + 8], "little")
        for rc in RC:
            C = [A[x] ^ A[x + 5] ^ A[x + 10] ^ A[x + 15] ^ A[x + 20] for x in range(5)]
            Dv = [C[(x + 4) % 5] ^ rol(C[(x + 1) % 5], 1) for x in range(5)]
            A = [A[i] ^ Dv[i % 5] for i in range(25)]
            B = [0] * 25
            for x in range(5):
                for y in range(5): B[y + 5 * ((2 * x + 3 * y) % 5)] = rol(A[x + 5 * y], ROT[x + 5 * y])
            A = [B[i] ^ (~B[(i % 5 + 1) % 5 + 5 * (i // 5)] & B[(i % 5 + 2) % 5 + 5 * (i // 5)]) for i in range(25)]
            A[0] ^= rc
    return b"".join(A[i].to_bytes(8, "little") for i in range(4))


def _ripemd160(data):                   # for Pythons whose OpenSSL leaves RIPEMD-160 out
    R1 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8,
          3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12, 1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2,
          4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13]
    R2 = [5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12, 6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2,
          15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13, 8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14,
          12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11]
    S1 = [11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8, 7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12,
          11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5, 11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12,
          9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6]
    S2 = [8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6, 9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11,
          9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5, 15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8,
          8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11]
    K1 = [0, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E]
    K2 = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0]
    M = 2**32 - 1
    rol = lambda v, n: ((v << n) | (v >> (32 - n))) & M
    def f(j, x, y, z):
        return [x ^ y ^ z, (x & y) | (~x & z), (x | ~y) ^ z, (x & z) | (y & ~z), x ^ (y | ~z)][j // 16] & M
    h = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0]
    msg = bytearray(data) + b"\x80"
    while len(msg) % 64 != 56: msg += b"\x00"
    msg += (8 * len(data)).to_bytes(8, "little")
    for off in range(0, len(msg), 64):
        X = [int.from_bytes(msg[off + 4 * i: off + 4 * i + 4], "little") for i in range(16)]
        al, bl, cl, dl, el = h; ar, br, cr, dr, er = h
        for j in range(80):
            t = (rol((al + f(j, bl, cl, dl) + X[R1[j]] + K1[j // 16]) & M, S1[j]) + el) & M
            al, el, dl, cl, bl = el, dl, rol(cl, 10), bl, t
            t = (rol((ar + f(79 - j, br, cr, dr) + X[R2[j]] + K2[j // 16]) & M, S2[j]) + er) & M
            ar, er, dr, cr, br = er, dr, rol(cr, 10), br, t
        h = [(h[1] + cl + dr) & M, (h[2] + dl + er) & M, (h[3] + el + ar) & M, (h[4] + al + br) & M, (h[0] + bl + cr) & M]
    return b"".join(v.to_bytes(4, "little") for v in h)


def _sha512_256(data):                  # SHA-512 with its own IV, cut to 32 bytes (FIPS 180-4)
    K = [int(k, 16) for k in """428a2f98d728ae22 7137449123ef65cd b5c0fbcfec4d3b2f e9b5dba58189dbbc 3956c25bf348b538
        59f111f1b605d019 923f82a4af194f9b ab1c5ed5da6d8118 d807aa98a3030242 12835b0145706fbe 243185be4ee4b28c
        550c7dc3d5ffb4e2 72be5d74f27b896f 80deb1fe3b1696b1 9bdc06a725c71235 c19bf174cf692694 e49b69c19ef14ad2
        efbe4786384f25e3 0fc19dc68b8cd5b5 240ca1cc77ac9c65 2de92c6f592b0275 4a7484aa6ea6e483 5cb0a9dcbd41fbd4
        76f988da831153b5 983e5152ee66dfab a831c66d2db43210 b00327c898fb213f bf597fc7beef0ee4 c6e00bf33da88fc2
        d5a79147930aa725 06ca6351e003826f 142929670a0e6e70 27b70a8546d22ffc 2e1b21385c26c926 4d2c6dfc5ac42aed
        53380d139d95b3df 650a73548baf63de 766a0abb3c77b2a8 81c2c92e47edaee6 92722c851482353b a2bfe8a14cf10364
        a81a664bbc423001 c24b8b70d0f89791 c76c51a30654be30 d192e819d6ef5218 d69906245565a910 f40e35855771202a
        106aa07032bbd1b8 19a4c116b8d2d0c8 1e376c085141ab53 2748774cdf8eeb99 34b0bcb5e19b48a8 391c0cb3c5c95a63
        4ed8aa4ae3418acb 5b9cca4f7763e373 682e6ff3d6b2b8a3 748f82ee5defb2fc 78a5636f43172f60 84c87814a1f0ab72
        8cc702081a6439ec 90befffa23631e28 a4506cebde82bde9 bef9a3f7b2c67915 c67178f2e372532b ca273eceea26619c
        d186b8c721c0c207 eada7dd6cde0eb1e f57d4f7fee6ed178 06f067aa72176fba 0a637dc5a2c898a6 113f9804bef90dae
        1b710b35131c471b 28db77f523047d84 32caab7b40c72493 3c9ebe0a15c9bebc 431d67c49c100d4c 4cc5d4becb3e42b6
        597f299cfc657e2a 5fcb6fab3ad6faec 6c44198c4a475817""".split()]
    h = [0x22312194fc2bf72c, 0x9f555fa3c84c64c2, 0x2393b86b6f53b151, 0x963877195940eabd,
         0x96283ee2a88effe3, 0xbe5e1e2553863992, 0x2b0199fc2c85b8aa, 0x0eb72ddc81c52ca2]
    M = 2**64 - 1
    ror = lambda v, n: ((v >> n) | (v << (64 - n))) & M
    msg = bytearray(data) + b"\x80"
    while len(msg) % 128 != 112: msg += b"\x00"
    msg += (8 * len(data)).to_bytes(16, "big")
    for off in range(0, len(msg), 128):
        w = [int.from_bytes(msg[off + 8 * i: off + 8 * i + 8], "big") for i in range(16)]
        for t in range(16, 80):
            s0 = ror(w[t - 15], 1) ^ ror(w[t - 15], 8) ^ (w[t - 15] >> 7)
            s1 = ror(w[t - 2], 19) ^ ror(w[t - 2], 61) ^ (w[t - 2] >> 6)
            w.append((w[t - 16] + s0 + w[t - 7] + s1) & M)
        a, b, c, d, e, f, g, hh = h
        for t in range(80):
            t1 = (hh + (ror(e, 14) ^ ror(e, 18) ^ ror(e, 41)) + ((e & f) ^ (~e & g)) + K[t] + w[t]) & M
            t2 = ((ror(a, 28) ^ ror(a, 34) ^ ror(a, 39)) + ((a & b) ^ (a & c) ^ (b & c))) & M
            hh, g, f, e, d, c, b, a = g, f, e, (d + t1) & M, c, b, a, (t1 + t2) & M
        h = [(x + y) & M for x, y in zip(h, [a, b, c, d, e, f, g, hh])]
    return b"".join(v.to_bytes(8, "big") for v in h)[:32]


def ripemd160(data):
    if not PURE:
        try: return hashlib.new("ripemd160", data).digest()
        except ValueError: pass
    return _ripemd160(data)


def sha512_256(data):
    if not PURE:
        try: return hashlib.new("sha512_256", data).digest()
        except ValueError: pass
    return _sha512_256(data)


def sha3_256(data):                     # FIPS 202 (Tor's onion checksum)
    return keccak256(data, 0x06) if PURE else hashlib.sha3_256(data).digest()


def sha256(data): return hashlib.sha256(data).digest()
def hash160(data): return ripemd160(sha256(data))


# ---------------------------------------------------------------- encodings
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def b58(b):
    n, out = int.from_bytes(b, "big"), ""
    while n:
        n, r = divmod(n, 58); out = B58[r] + out
    return "1" * (len(b) - len(b.lstrip(b"\x00"))) + out


def b58decode(s):
    n = 0
    for c in s:
        if c not in B58: raise ValueError(f"'{c}' is not a Base58 character")
        n = n * 58 + B58.index(c)
    body = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    return b"\x00" * (len(s) - len(s.lstrip("1"))) + body


def b58check(payload): return b58(payload + sha256(sha256(payload))[:4])


def b58check_decode(s):
    d = b58decode(s)
    if len(d) < 5 or sha256(sha256(d[:-4]))[:4] != d[-4:]: raise ValueError("bad Base58Check checksum")
    return d[:-4]


def bech32(hrp, data8, witness=None):
    acc = bits = 0; d5 = [] if witness is None else [witness]
    for b in data8:
        acc, bits = (acc << 8) | b, bits + 8
        while bits >= 5: bits -= 5; d5.append((acc >> bits) & 31)
    if bits: d5.append((acc << (5 - bits)) & 31)
    gen = [0x3b6a57b2, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3]
    chk = 1
    for v in [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp] + d5 + [0] * 6:
        top = chk >> 25; chk = ((chk & 0x1ffffff) << 5) ^ v
        for i in range(5):
            if (top >> i) & 1: chk ^= gen[i]
    chk ^= 1
    return hrp + "1" + "".join(BECH32[v] for v in d5 + [(chk >> 5 * (5 - i)) & 31 for i in range(6)])


def bech32_decode(s, hrp):             # -> the 8-bit data; checks the hrp and the checksum
    s = s.strip().lower()
    if not s.startswith(hrp + "1") or any(c not in BECH32 for c in s[len(hrp) + 1:]):
        raise ValueError(f"not a {hrp}1... string")
    d5 = [BECH32.index(c) for c in s[len(hrp) + 1:]]
    if len(d5) < 7: raise ValueError(f"not a {hrp}1... string")
    acc = bits = 0; out = bytearray()
    for v in d5[:-6]:
        acc, bits = (acc << 5) | v, bits + 5
        while bits >= 8: bits -= 8; out.append((acc >> bits) & 255)
    if bech32(hrp, bytes(out)) != s: raise ValueError(f"bad {hrp} checksum")
    return bytes(out)


def monero_b58(data):                   # 8-byte blocks -> 11 chars, a shorter last block -> fewer
    sizes, out = [0, 2, 3, 5, 6, 7, 9, 10, 11], ""
    for i in range(0, len(data), 8):
        chunk = data[i:i + 8]; n, s = int.from_bytes(chunk, "big"), ""
        for _ in range(sizes[len(chunk)]):
            n, r = divmod(n, 58); s = B58[r] + s
        out += s
    return out


def crc16(b):                           # CRC-16/XMODEM
    crc = 0
    for x in b:
        crc ^= x << 8
        for _ in range(8): crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def strkey(version, payload):           # Stellar: base32(version || payload || CRC16 LE)
    v = bytes([version]) + payload
    return base64.b32encode(v + crc16(v).to_bytes(2, "little")).decode().rstrip("=")


def strkey_decode(s, version):
    raw = base64.b32decode(s + "=" * (-len(s) % 8))
    if raw[0] != version or crc16(raw[:-2]).to_bytes(2, "little") != raw[-2:]: raise ValueError("bad Stellar key")
    return raw[1:-2]


def bits11(data):                       # Algorand: LSB-first 11-bit groups
    acc = bits = 0; out = []
    for b in data:
        acc |= b << bits; bits += 8
        if bits >= 11: out.append(acc & 2047); acc >>= 11; bits -= 11
    if bits: out.append(acc & 2047)
    return out


# BIP-39 English (MIT; github.com/bitcoin/bips bip-0039/english.txt): Algorand's 25 words.
BIP39 = """
abandon ability able about above absent absorb abstract absurd abuse access accident account accuse achieve acid
acoustic acquire across act action actor actress actual adapt add addict address adjust admit adult advance
advice aerobic affair afford afraid again age agent agree ahead aim air airport aisle alarm album
alcohol alert alien all alley allow almost alone alpha already also alter always amateur amazing among
amount amused analyst anchor ancient anger angle angry animal ankle announce annual another answer antenna antique
anxiety any apart apology appear apple approve april arch arctic area arena argue arm armed armor
army around arrange arrest arrive arrow art artefact artist artwork ask aspect assault asset assist assume
asthma athlete atom attack attend attitude attract auction audit august aunt author auto autumn average avocado
avoid awake aware away awesome awful awkward axis baby bachelor bacon badge bag balance balcony ball
bamboo banana banner bar barely bargain barrel base basic basket battle beach bean beauty because become
beef before begin behave behind believe below belt bench benefit best betray better between beyond bicycle
bid bike bind biology bird birth bitter black blade blame blanket blast bleak bless blind blood
blossom blouse blue blur blush board boat body boil bomb bone bonus book boost border boring
borrow boss bottom bounce box boy bracket brain brand brass brave bread breeze brick bridge brief
bright bring brisk broccoli broken bronze broom brother brown brush bubble buddy budget buffalo build bulb
bulk bullet bundle bunker burden burger burst bus business busy butter buyer buzz cabbage cabin cable
cactus cage cake call calm camera camp can canal cancel candy cannon canoe canvas canyon capable
capital captain car carbon card cargo carpet carry cart case cash casino castle casual cat catalog
catch category cattle caught cause caution cave ceiling celery cement census century cereal certain chair chalk
champion change chaos chapter charge chase chat cheap check cheese chef cherry chest chicken chief child
chimney choice choose chronic chuckle chunk churn cigar cinnamon circle citizen city civil claim clap clarify
claw clay clean clerk clever click client cliff climb clinic clip clock clog close cloth cloud
clown club clump cluster clutch coach coast coconut code coffee coil coin collect color column combine
come comfort comic common company concert conduct confirm congress connect consider control convince cook cool copper
copy coral core corn correct cost cotton couch country couple course cousin cover coyote crack cradle
craft cram crane crash crater crawl crazy cream credit creek crew cricket crime crisp critic crop
cross crouch crowd crucial cruel cruise crumble crunch crush cry crystal cube culture cup cupboard curious
current curtain curve cushion custom cute cycle dad damage damp dance danger daring dash daughter dawn
day deal debate debris decade december decide decline decorate decrease deer defense define defy degree delay
deliver demand demise denial dentist deny depart depend deposit depth deputy derive describe desert design desk
despair destroy detail detect develop device devote diagram dial diamond diary dice diesel diet differ digital
dignity dilemma dinner dinosaur direct dirt disagree discover disease dish dismiss disorder display distance divert divide
divorce dizzy doctor document dog doll dolphin domain donate donkey donor door dose double dove draft
dragon drama drastic draw dream dress drift drill drink drip drive drop drum dry duck dumb
dune during dust dutch duty dwarf dynamic eager eagle early earn earth easily east easy echo
ecology economy edge edit educate effort egg eight either elbow elder electric elegant element elephant elevator
elite else embark embody embrace emerge emotion employ empower empty enable enact end endless endorse enemy
energy enforce engage engine enhance enjoy enlist enough enrich enroll ensure enter entire entry envelope episode
equal equip era erase erode erosion error erupt escape essay essence estate eternal ethics evidence evil
evoke evolve exact example excess exchange excite exclude excuse execute exercise exhaust exhibit exile exist exit
exotic expand expect expire explain expose express extend extra eye eyebrow fabric face faculty fade faint
faith fall false fame family famous fan fancy fantasy farm fashion fat fatal father fatigue fault
favorite feature february federal fee feed feel female fence festival fetch fever few fiber fiction field
figure file film filter final find fine finger finish fire firm first fiscal fish fit fitness
fix flag flame flash flat flavor flee flight flip float flock floor flower fluid flush fly
foam focus fog foil fold follow food foot force forest forget fork fortune forum forward fossil
foster found fox fragile frame frequent fresh friend fringe frog front frost frown frozen fruit fuel
fun funny furnace fury future gadget gain galaxy gallery game gap garage garbage garden garlic garment
gas gasp gate gather gauge gaze general genius genre gentle genuine gesture ghost giant gift giggle
ginger giraffe girl give glad glance glare glass glide glimpse globe gloom glory glove glow glue
goat goddess gold good goose gorilla gospel gossip govern gown grab grace grain grant grape grass
gravity great green grid grief grit grocery group grow grunt guard guess guide guilt guitar gun
gym habit hair half hammer hamster hand happy harbor hard harsh harvest hat have hawk hazard
head health heart heavy hedgehog height hello helmet help hen hero hidden high hill hint hip
hire history hobby hockey hold hole holiday hollow home honey hood hope horn horror horse hospital
host hotel hour hover hub huge human humble humor hundred hungry hunt hurdle hurry hurt husband
hybrid ice icon idea identify idle ignore ill illegal illness image imitate immense immune impact impose
improve impulse inch include income increase index indicate indoor industry infant inflict inform inhale inherit initial
inject injury inmate inner innocent input inquiry insane insect inside inspire install intact interest into invest
invite involve iron island isolate issue item ivory jacket jaguar jar jazz jealous jeans jelly jewel
job join joke journey joy judge juice jump jungle junior junk just kangaroo keen keep ketchup
key kick kid kidney kind kingdom kiss kit kitchen kite kitten kiwi knee knife knock know
lab label labor ladder lady lake lamp language laptop large later latin laugh laundry lava law
lawn lawsuit layer lazy leader leaf learn leave lecture left leg legal legend leisure lemon lend
length lens leopard lesson letter level liar liberty library license life lift light like limb limit
link lion liquid list little live lizard load loan lobster local lock logic lonely long loop
lottery loud lounge love loyal lucky luggage lumber lunar lunch luxury lyrics machine mad magic magnet
maid mail main major make mammal man manage mandate mango mansion manual maple marble march margin
marine market marriage mask mass master match material math matrix matter maximum maze meadow mean measure
meat mechanic medal media melody melt member memory mention menu mercy merge merit merry mesh message
metal method middle midnight milk million mimic mind minimum minor minute miracle mirror misery miss mistake
mix mixed mixture mobile model modify mom moment monitor monkey monster month moon moral more morning
mosquito mother motion motor mountain mouse move movie much muffin mule multiply muscle museum mushroom music
must mutual myself mystery myth naive name napkin narrow nasty nation nature near neck need negative
neglect neither nephew nerve nest net network neutral never news next nice night noble noise nominee
noodle normal north nose notable note nothing notice novel now nuclear number nurse nut oak obey
object oblige obscure observe obtain obvious occur ocean october odor off offer office often oil okay
old olive olympic omit once one onion online only open opera opinion oppose option orange orbit
orchard order ordinary organ orient original orphan ostrich other outdoor outer output outside oval oven over
own owner oxygen oyster ozone pact paddle page pair palace palm panda panel panic panther paper
parade parent park parrot party pass patch path patient patrol pattern pause pave payment peace peanut
pear peasant pelican pen penalty pencil people pepper perfect permit person pet phone photo phrase physical
piano picnic picture piece pig pigeon pill pilot pink pioneer pipe pistol pitch pizza place planet
plastic plate play please pledge pluck plug plunge poem poet point polar pole police pond pony
pool popular portion position possible post potato pottery poverty powder power practice praise predict prefer prepare
present pretty prevent price pride primary print priority prison private prize problem process produce profit program
project promote proof property prosper protect proud provide public pudding pull pulp pulse pumpkin punch pupil
puppy purchase purity purpose purse push put puzzle pyramid quality quantum quarter question quick quit quiz
quote rabbit raccoon race rack radar radio rail rain raise rally ramp ranch random range rapid
rare rate rather raven raw razor ready real reason rebel rebuild recall receive recipe record recycle
reduce reflect reform refuse region regret regular reject relax release relief rely remain remember remind remove
render renew rent reopen repair repeat replace report require rescue resemble resist resource response result retire
retreat return reunion reveal review reward rhythm rib ribbon rice rich ride ridge rifle right rigid
ring riot ripple risk ritual rival river road roast robot robust rocket romance roof rookie room
rose rotate rough round route royal rubber rude rug rule run runway rural sad saddle sadness
safe sail salad salmon salon salt salute same sample sand satisfy satoshi sauce sausage save say
scale scan scare scatter scene scheme school science scissors scorpion scout scrap screen script scrub sea
search season seat second secret section security seed seek segment select sell seminar senior sense sentence
series service session settle setup seven shadow shaft shallow share shed shell sheriff shield shift shine
ship shiver shock shoe shoot shop short shoulder shove shrimp shrug shuffle shy sibling sick side
siege sight sign silent silk silly silver similar simple since sing siren sister situate six size
skate sketch ski skill skin skirt skull slab slam sleep slender slice slide slight slim slogan
slot slow slush small smart smile smoke smooth snack snake snap sniff snow soap soccer social
sock soda soft solar soldier solid solution solve someone song soon sorry sort soul sound soup
source south space spare spatial spawn speak special speed spell spend sphere spice spider spike spin
spirit split spoil sponsor spoon sport spot spray spread spring spy square squeeze squirrel stable stadium
staff stage stairs stamp stand start state stay steak steel stem step stereo stick still sting
stock stomach stone stool story stove strategy street strike strong struggle student stuff stumble style subject
submit subway success such sudden suffer sugar suggest suit summer sun sunny sunset super supply supreme
sure surface surge surprise surround survey suspect sustain swallow swamp swap swarm swear sweet swift swim
swing switch sword symbol symptom syrup system table tackle tag tail talent talk tank tape target
task taste tattoo taxi teach team tell ten tenant tennis tent term test text thank that
theme then theory there they thing this thought three thrive throw thumb thunder ticket tide tiger
tilt timber time tiny tip tired tissue title toast tobacco today toddler toe together toilet token
tomato tomorrow tone tongue tonight tool tooth top topic topple torch tornado tortoise toss total tourist
toward tower town toy track trade traffic tragic train transfer trap trash travel tray treat tree
trend trial tribe trick trigger trim trip trophy trouble truck true truly trumpet trust truth try
tube tuition tumble tuna tunnel turkey turn turtle twelve twenty twice twin twist two type typical
ugly umbrella unable unaware uncle uncover under undo unfair unfold unhappy uniform unique unit universe unknown
unlock until unusual unveil update upgrade uphold upon upper upset urban urge usage use used useful
useless usual utility vacant vacuum vague valid valley valve van vanish vapor various vast vault vehicle
velvet vendor venture venue verb verify version very vessel veteran viable vibrant vicious victory video view
village vintage violin virtual virus visa visit visual vital vivid vocal voice void volcano volume vote
voyage wage wagon wait walk wall walnut want warfare warm warrior wash wasp waste water wave
way wealth weapon wear weasel weather web wedding weekend weird welcome west wet whale what wheat
wheel when where whip whisper wide width wife wild will win window wine wing wink winner
winter wire wisdom wise wish witness wolf woman wonder wood wool word work world worry worth
wrap wreck wrestle wrist write wrong yard year yellow you young youth zebra zero zone zoo
""".split()

# ---------------------------------------------------------------- per coin
# Address and WIF bytes, from each coin's chainparams.cpp (mainnet). Several
# coins share bytes (DigiByte's addresses use Dogecoin's 0x1E, its WIF is
# Bitcoin's 0x80), so the coin is always named, never guessed from a key.
WIF_VERSION = {"btc": 0x80, "bc1q": 0x80, "ltc": 0xB0, "ltc1q": 0xB0, "doge": 0x9E,
               "dash": 0xCC, "dgb": 0x80, "rvn": 0x80, "ppc": 0xB7, "rdd": 0xBD}
B58_VERSION = {"btc": 0x00, "ltc": 0x30, "doge": 0x1E,
               "dash": 0x4C, "dgb": 0x1E, "rvn": 0x3C, "ppc": 0x37, "rdd": 0x3D}
SEGWIT_HRP = {"bc1q": "bc", "ltc1q": "ltc"}
COSMOS = ("cosmos", "osmo", "juno", "stars", "akash", "celestia")


def secp_address(coin, k, hrp="cosmos"):
    pt = ec_mul(k)
    if coin in ("eth", "trx"):
        h20 = keccak256(pt[0].to_bytes(32, "big") + pt[1].to_bytes(32, "big"))[12:]
        if coin == "trx": return b58check(b"\x41" + h20)
        low = h20.hex(); hk = keccak256(low.encode()).hex()
        return "0x" + "".join(c.upper() if int(hk[i], 16) >= 8 else c for i, c in enumerate(low))
    if coin == "npub": return bech32("npub", pt[0].to_bytes(32, "big"))   # NIP-19: the x-only key (BIP340)
    h = hash160(compressed(pt))
    if coin in SEGWIT_HRP: return bech32(SEGWIT_HRP[coin], h, witness=0)
    if coin == "atom": return bech32(hrp, h)
    return b58check(bytes([B58_VERSION[coin]]) + h)


def secp_lines(coin, k, hrp):
    lines = [("Address", secp_address(coin, k, hrp)), ("Private key", f"{k:064x}")]
    if coin == "npub":
        lines += [("nsec", bech32("nsec", k.to_bytes(32, "big"))), ("Public key", f"{ec_mul(k)[0]:064x}")]
    if coin in WIF_VERSION:
        w = b58check(bytes([WIF_VERSION[coin]]) + k.to_bytes(32, "big") + b"\x01")
        lines.append(("WIF", w))
        if coin in SEGWIT_HRP: lines.append(("Electrum import", "p2wpkh:" + w))
    if coin == "atom":
        h = hash160(compressed(ec_mul(k)))
        lines += [("Also on", bech32(c, h)) for c in COSMOS if c != hrp]
    return lines


def xmr_lines(s, v=None):
    s %= L
    if v is None:                       # the standard view key, derived from the spend key
        v = int.from_bytes(keccak256(s.to_bytes(32, "little")), "little") % L
    v %= L
    data = b"\x12" + ed_mul(s) + ed_mul(v)
    return [("Address", monero_b58(data + keccak256(data)[:4])),
            ("Secret spend key", s.to_bytes(32, "little").hex()), ("Secret view key", v.to_bytes(32, "little").hex())]


def seed_lines(coin, seed):
    pub = seed_pubkey(seed)
    if coin == "sol":
        return [("Address", b58(pub)), ("Private key", b58(seed + pub)), ("Seed", seed.hex())]
    if coin == "xlm":
        return [("Address", strkey(6 << 3, pub)), ("Secret key", strkey(18 << 3, seed))]
    if coin == "algo":
        words = [BIP39[i] for i in bits11(seed)] + [BIP39[bits11(sha512_256(seed)[:2])[0]]]
        return [("Address", base64.b32encode(pub + sha512_256(pub)[-4:]).decode().rstrip("=")), ("Mnemonic", " ".join(words))]
    return [("Address", bech32("erd", pub)), ("Seed", seed.hex())]


ONION_SK_HEADER = b"== ed25519v1-secret: type0 ==\x00\x00\x00"
ONION_PK_HEADER = b"== ed25519v1-public: type0 ==\x00\x00\x00"


def onion_address(pub):                 # base32(A | SHA3-256(".onion checksum" | A | 3)[:2] | 3), lowercase
    chk = sha3_256(b".onion checksum" + pub + b"\x03")[:2]
    return base64.b32encode(pub + chk + b"\x03").decode().lower()


def onion_lines(path):                  # a key folder, or its hs_ed25519_secret_key
    folder = path if os.path.isdir(path) else None
    sk = open(os.path.join(folder, "hs_ed25519_secret_key") if folder else path, "rb").read()
    if len(sk) != 96 or sk[:32] != ONION_SK_HEADER: raise ValueError("not a Tor v3 hs_ed25519_secret_key file (96 bytes, ed25519v1-secret header)")
    a = int.from_bytes(sk[32:64], "little")
    if a % 8 or a >> 254 != 1: raise ValueError("the secret scalar isn't clamped (low 3 bits 0, bit 254 set, bit 255 clear)")
    pub = ed_mul(a)
    addr = onion_address(pub) + ".onion"
    lines = [("Address", addr), ("Secret key file", "OK (header, clamped scalar)")]
    if folder:
        pk_file, host_file = os.path.join(folder, "hs_ed25519_public_key"), os.path.join(folder, "hostname")
        if os.path.exists(pk_file):
            pk = open(pk_file, "rb").read()
            lines.append(("Public key file", "OK (matches the secret)" if pk == ONION_PK_HEADER + pub else "DOES NOT MATCH the secret key"))
        if os.path.exists(host_file):
            host = open(host_file, "rb").read().decode(errors="replace").strip()
            lines.append(("hostname file", "OK" if host == addr else f"DOES NOT MATCH ({host})"))
    return lines


def hex32(s, what="key"):
    s = s[2:] if s[:2] in ("0x", "0X") else s
    if len(s) != 64: raise ValueError(f"the {what} is 64 hex characters, got {len(s)}")
    return bytes.fromhex(s)


def parse_secp(coin, key):
    if key.startswith("p2wpkh:"): key = key[7:]
    if coin == "npub" and key.lower().startswith("nsec1"):
        d = bech32_decode(key, "nsec")
        if len(d) != 32: raise ValueError("an nsec holds 32 bytes")
        key = d.hex()
    bare = key[2:] if key[:2] in ("0x", "0X") else key
    if len(bare) == 64 and all(c in "0123456789abcdefABCDEF" for c in bare):
        k = int.from_bytes(bytes.fromhex(bare), "big")
    else:                               # WIF: version || key || 01 (compressed)
        d = b58check_decode(key)
        if len(d) not in (33, 34) or d[0] not in WIF_VERSION.values(): raise ValueError("not a WIF private key")
        if coin in WIF_VERSION and d[0] != WIF_VERSION[coin]: raise ValueError(f"that WIF is not a {coin} key")
        if len(d) == 33: print("Note: this WIF has no compressed flag; the address below is for the compressed key")
        k = int.from_bytes(d[1:33], "big")
    if not 0 < k < N: raise ValueError("the private key must be between 1 and n-1")
    return k


def parse_seed(coin, key):
    key = key.strip()
    if len(key) == 64 and all(c in "0123456789abcdefABCDEF" for c in key): return bytes.fromhex(key)
    if coin == "sol":
        raw = bytes(json.loads(key)) if key.startswith("[") else b58decode(key)
        if len(raw) != 64: raise ValueError("a Solana private key / keypair is 64 bytes")
        if seed_pubkey(raw[:32]) != raw[32:]: raise ValueError("this keypair's public half doesn't belong to its seed")
        return raw[:32]
    if coin == "xlm": return strkey_decode(key, 18 << 3)
    if coin == "algo":
        words = key.split()
        if len(words) != 25 or any(w not in BIP39 for w in words): raise ValueError("an Algorand mnemonic is 25 BIP-39 words")
        acc = bits = 0; out = bytearray()
        for w in words[:24]:
            acc |= BIP39.index(w) << bits; bits += 11
            while bits >= 8: out.append(acc & 255); acc >>= 8; bits -= 8
        seed = bytes(out[:32])
        if BIP39[bits11(sha512_256(seed)[:2])[0]] != words[24]: raise ValueError("the checksum word doesn't match")
        return seed
    if coin == "egld":                  # a PEM file: base64 of hex(seed || public key)
        text = open(key).read() if os.path.exists(key) else key
        body = "".join(l.strip() for l in text.splitlines() if l.strip() and not l.startswith("-----"))
        hexed = base64.b64decode(body).decode()
        seed, pub = bytes.fromhex(hexed[:64]), bytes.fromhex(hexed[64:128])
        if seed_pubkey(seed) != pub: raise ValueError("the PEM's public key doesn't belong to its seed")
        return seed
    raise ValueError("unknown key format")


def main(argv):
    args, hrp, expect, view = [], "cosmos", None, None
    i = 0
    while i < len(argv):
        if argv[i] in ("-hrp", "--hrp"): hrp = argv[i + 1].lower(); i += 2
        elif argv[i] in ("-view", "--view"): view = argv[i + 1]; i += 2
        elif argv[i] in ("-address", "--address"): expect = argv[i + 1]; i += 2
        else: args.append(argv[i]); i += 1
    if not args or args[0] in ("-h", "-help", "--help"):
        print(__doc__); return 0
    combine = args[0] == "combine"
    if combine: args = args[1:]
    if len(args) < 2:
        print(__doc__); return 2
    coin = args[0].lower()
    try:
        if coin in ("eth", "trx", "atom", "npub") or coin in WIF_VERSION:
            k = parse_secp(coin, args[1])
            if combine:
                if len(args) < 3: raise ValueError("combine needs <your secret> <offset> [variant]")
                v = int(args[3]) if len(args) > 3 else 0
                k = (k + int(args[2], 16)) % N
                k = k * pow(LAMBDA, v % 3, N) % N
                if v >= 3: k = (N - k) % N
            lines = secp_lines(coin, k, hrp)
        elif coin == "xmr":
            s = int.from_bytes(hex32(args[1], "secret spend key"), "little")
            if combine:
                if len(args) < 3: raise ValueError("combine needs <your secret spend key> <offset>")
                s = (s + int(args[2], 16)) % L
            v = int.from_bytes(hex32(view, "secret view key"), "little") if view is not None else None
            lines = xmr_lines(s, v)
        elif coin == "onion":
            if combine: raise ValueError("onion has no combine (no -pubkey mode: Tor needs the whole expanded secret)")
            lines = onion_lines(" ".join(args[1:]))
        elif coin in ("sol", "xlm", "algo", "egld"):
            if combine: raise ValueError(f"{coin} has no combine: its search hashes the secret seed (no -pubkey mode)")
            lines = seed_lines(coin, parse_seed(coin, " ".join(args[1:])))
        else:
            raise ValueError(f"unknown coin '{coin}'")
    except (ValueError, OSError) as e:
        print(f"Error: {e}"); return 2
    width = max(len(name) for name, _ in lines)
    print(f"{'Coin':{width}s} : {coin}" + (f" ({hrp})" if coin == "atom" else ""))
    for name, value in lines: print(f"{name:{width}s} : {value}")
    if expect is not None:
        addr = lines[0][1]
        if coin == "onion" and not expect.lower().endswith(".onion"): expect += ".onion"
        same = addr.lower() == expect.lower() if coin in ("eth", "onion") else addr == expect
        print("MATCH" if same else f"NO MATCH (expected {expect})")
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
