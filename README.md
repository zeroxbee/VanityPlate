# VanityPlate

A quite fast CUDA vanity address generator for 16 coins, Tor onion services
and Nostr keys, with start and end patterns and wallet-importable keys.
Personalized plates for your wallets.

- **16 coins in one:** Bitcoin (legacy and SegWit), Ethereum and every EVM
  chain, Tron, Litecoin (legacy and SegWit), Dogecoin, Dash, DigiByte,
  Ravencoin, Peercoin, Reddcoin, Cosmos chains, Monero, Solana, Stellar,
  Algorand and MultiversX.
- **Tor onion services:** v3 `.onion` addresses with your prefix, ~11 Gkey/s
  (8 characters in under 2 minutes); it writes the key folder Tor reads.
- **Nostr keys:** `npub1…` public keys with your start and end, ~40 G npubs/s
  (8 characters in about 30 seconds), with the `nsec` for your Nostr client.
- **Start and end patterns:** the beginning, the end or both, with `_` wildcards
  anywhere. Ends include the checksum characters, so you get real address ends.
  Monero too: its end is searched with a view key of its own, so start + end
  costs about the sum of the two, not the product.
- **Fast:** ~7 Gkey/s for Bitcoin and ~11 for Monero on an RTX 5080 (table below).
- **Your keys stay yours:** secrets come from your operating system's
  cryptographic generator, and for most coins (all but Solana, Stellar, Algorand
  and MultiversX) the GPU only ever sees a public key. Or bring your own public
  key and keep the secret on another machine.
- **Every match double-checked:** a separate, plain check module re-derives each
  found address before it's shown, and `verify.py` lets you check any key yourself.
- **Wallet-ready output:** WIF, Electrum, Phantom/Solflare, Keplr, Algorand's
  25 words, MultiversX PEM, Monero "restore from keys", Nostr `nsec`.
- **Multi-GPU support:** every GPU at once (`-allgpus`) or the ones you pick
  (`-devices 0,2`); the CPU can help too (`-usecpu`).
- **Windows and Linux:** native builds from the same source with the same GPU
  code, prebuilt packages, nothing else to install. RTX 20xx through 50xx.
- **Tells you how long:** the odds before it starts, the expected time at your
  GPU's measured speed, the search time of every match, and `-benchmark` for
  your GPU's numbers.
- **Automatic keyspace hopping:** every 2 minutes (`-hoptime <s>` to change it)
  the search jumps to a fresh random key, so it keeps moving through random parts
  of the keyspace instead of walking one long stretch from a single key.

## Speed (on an RTX 5080)

`vanityplate -benchmark` (one key = one private key whose address was checked;
start: 8-12 fixed chars, end: 8-11), measured on Linux; Windows reads up to 2%
lower:

```
--------------------------------------------
Coin    Start            End
--------------------------------------------
BTC     7.259 Gkey/s     6.249 Gkey/s
BC1Q    7.105 Gkey/s     7.084 Gkey/s
ETH     3.082 Gkey/s     (as start)
TRX     3.093 Gkey/s     2.743 Gkey/s
LTC     7.228 Gkey/s     6.317 Gkey/s
LTC1Q   7.100 Gkey/s     7.080 Gkey/s
DOGE    7.226 Gkey/s     6.316 Gkey/s
DASH    7.226 Gkey/s     6.315 Gkey/s
DGB     7.226 Gkey/s     6.315 Gkey/s
RVN     7.226 Gkey/s     6.314 Gkey/s
PPC     7.225 Gkey/s     6.315 Gkey/s
RDD     7.226 Gkey/s     6.314 Gkey/s
ATOM    7.098 Gkey/s     7.079 Gkey/s
XMR     11.047 Gkey/s    9.804 Gkey/s
SOL     579.8 Mkey/s     559.8 Mkey/s
XLM     580.4 Mkey/s     558.2 Mkey/s
ALGO    576.2 Mkey/s     561.8 Mkey/s
EGLD    578.6 Mkey/s     564.8 Mkey/s
ONION   10.989 Gkey/s    (prefixes only)
NPUB    39.422 Gkey/s    38.791 Gkey/s
--------------------------------------------
```

Shorter end patterns run slower but are found in seconds anyway: the Base58
coins at about half speed up to 6 end characters (the checksum decides those),
Monero at ~55% with 7 and ~2 Gkey/s up to 6, npub at ~14 Gkey/s up to 7.

Your GPU's numbers: `vanityplate -benchmark` measures every coin, start and end
patterns, and prints a table to share (10 s per test after a 2 s warm-up, about
8 minutes in all; `-coin btc` for one coin, `-seconds 30` for longer tests,
`-allgpus` for every GPU at once). Its keys are random and thrown away.
Please do feel free to share the speeds on your GPU :)

## Coins

| `-coin` | addresses | example pattern | you get (import) |
|---|---|---|---|
| `btc` | Bitcoin legacy `1…` | `1Moon`, `.K8` | private key (WIF, hex) |
| `bc1q` | Bitcoin SegWit `bc1q…` | `cafe`, `.cafe` | private key (WIF; Electrum `p2wpkh:`) |
| `eth` | Ethereum and every EVM chain (BNB, Polygon, Arbitrum, Base, …) | `dead`, `.beef` | private key |
| `trx` | Tron `T…` | `TMoon` | private key |
| `ltc` / `doge` | Litecoin `L…` / Dogecoin `D…` | `LMoon`, `D.Wow` | private key (WIF, hex) |
| `ltc1q` | Litecoin SegWit `ltc1q…` | `cafe`, `.cafe` | private key (WIF; Electrum-LTC `p2wpkh:`) |
| `dash` / `dgb` / `rvn` / `ppc` / `rdd` | Dash `X…`, DigiByte `D…`, Ravencoin `R…`, Peercoin `P…`, Reddcoin `R…` | `XkMoon`, `RMoon` | private key (WIF, hex) |
| `xmr` | Monero `4…` | `4AMoon`, `.cafe` | spend + view keys |
| `sol` | Solana | `Moon`, `Moon.moon` | Phantom/Solflare private key, keypair JSON |
| `xlm` | Stellar `G…` | `GAMOON`, `.MOON` | secret key `S…` |
| `algo` | Algorand | `MOON`, `MOON.CAFE` | 25-word mnemonic |
| `egld` | MultiversX `erd1…` | `cafe`, `.cafe` | PEM file (web wallet) |
| `atom` | Cosmos `cosmos1…`; other Cosmos chains with `-hrp osmo` etc. | `cafe`, `.cafe` | private key (Keplr) |
| `onion` | Tor v3 onion service `….onion` | `cafe` (prefixes) | key folder for Tor (`hs_ed25519_secret_key`) |
| `npub` | Nostr public key `npub1…` | `cafe`, `.cafe` | `nsec` (any Nostr client), hex |

USDT / USDC live at the address of their chain: ERC-20 / BEP-20 → `eth`,
TRC-20 → `trx`, SPL → `sol`, and so on.

Dash, DigiByte, Ravencoin, Peercoin and Reddcoin are Bitcoin's design with
their own address and key bytes, so they run Litecoin's GPU code at Litecoin's
speed, and `ltc1q` runs bc1q's. The address's first letter is fixed and its
second is limited (Dash: `Xa…` to `Xz…`; the program says which ones are possible).
DigiByte's `D…` addresses look like Dogecoin's (the same address byte), but its
WIF is its own: import it into a DigiByte wallet.

## Patterns

- `_` = any character. `X` is a normal character.
- Short patterns are padded: `1Moon` = starts with 1Moon.
- One `.` = the address end: `.moon` ends with moon, `1Moon.moon` both. Every coin;
  real ends, checksum characters included (Monero: the first 11 and the last 18
  characters, see below).
- Base58 coins match letters in either case. Fixed leads (`bc1q`, `erd1`,
  `cosmos1`, `npub1`) are optional.

vanityplate prints the odds before it starts and, a few seconds in, the
expected time at your GPU's actual speed.

## Quick start

Needs an NVIDIA GPU with compute capability 7.5 or newer (RTX 20xx / GTX 16xx
and up) and a current driver. Nothing else to install.

Download the package for your system from the Releases page, check it against
the SHA-256 sums published with it (Windows: `certutil -hashfile <file> SHA256`;
Linux: `sha256sum -c --ignore-missing SHA256SUMS`), and unpack it. Or build it yourself (see
Building below).

Windows (`vanityplate-v<version>-windows-x64.zip`):

```
vanityplate -coin btc -matching 1Moon
vanityplate -coin sol -matching Moon.moon
vanityplate -coin atom -hrp osmo -matching cafe
```

Linux (`vanityplate-v<version>-linux-x64.tar.gz`; needs glibc 2.38 or newer:
Ubuntu 24.04, Debian 13 or later; on older systems, build it):

```
./vanityplate -coin btc -matching 1Moon
./vanityplate -coin sol -matching Moon.moon
./vanityplate -coin atom -hrp osmo -matching cafe
```

`vanityplate -help` lists every option (`-count`, `-logfile`, `-allgpus`, `-pubkey`, …).

## How it stays safe

- The secret is created on your machine, from the operating system's
  cryptographic random generator, and never leaves it. For the secp256k1 coins,
  Monero and Tor onions the GPU only ever sees a public key and searches offsets
  from it (the split-key scheme); the program adds the offset to the secret itself.
- Every result is re-derived before it's printed by a separate, deliberately
  plain check module (`Source/src/verify/`) that shares no code with the
  search; a mismatch is reported loudly and not counted.
- Found keys are private keys. `-logfile` writes them in plain text: keep that
  file safe (the repo ignores `*.txt`, `*.pem` and onion key folders).
- Import a key into its wallet and check the address before you send real
  funds to it.

## Check it yourself

`verify.py`, next to the program, is a second check you can read in a few
minutes: one file, plain Python 3, no packages. Give it any key VanityPlate
printed, in any of the formats it prints:

```
python verify.py btc <WIF or hex> -address 1Moon...
python verify.py algo "the 25 words"
python verify.py egld wallet.pem
python verify.py onion cafe...onion        (the key folder VanityPlate wrote)
python verify.py npub nsec1... -address npub1cafe...
```

With `-address` it says MATCH or NO MATCH.

## Bring your own public key

To keep the secret on another machine: `vanityplate -coin btc -matching 1Moon
-pubkey <your public key>` searches from your public key and prints an offset;
`python verify.py combine btc <your secret> <offset> <n>`, run where the secret
is, gives the vanity address's private key. For the secp256k1 coins (Nostr
keys too) and Monero (its public spend key, also with end patterns); the seed coins (Solana, Stellar, Algorand, MultiversX)
hash the secret itself, so they can't, and onion services can't either (Tor needs the whole secret key on
the server).

## Monero end patterns

A Monero address is built from two keys: the spend key (the start of the
address) and the view key (the end). For `4AMoon.cafe` VanityPlate searches
the start with the spend key, then the end with a view key of its own, so the
two difficulties add up instead of multiplying. Import the result with your
wallet's "restore from keys" (address + spend key + view key; Monero GUI, CLI,
Feather and others). There is no 25-word seed for such an address: a seed would
fix the view key. Works with `-pubkey` too (the view key is made here; a view
key shows incoming funds but can't spend them).

## Tor onion services

`vanityplate -coin onion -matching cafe` finds a v3 address starting with
`cafe` and writes its key folder (`cafe….onion`) in the current directory:
`hs_ed25519_secret_key`, `hs_ed25519_public_key` and `hostname`, the files Tor
reads. Copy them into your onion service's `HiddenServiceDir` (Tor needs only
`hs_ed25519_secret_key`; keep it secret, owner-readable only) and restart Tor.

The first 51 characters of an onion address are the public key itself, so
prefixes need no hashing at all: ~11 Gkey/s on an RTX 5080, under 2 minutes for
8 characters, about an hour for 9. Prefixes only (up to 34 characters, `a-z`
and `2-7`, `_` = any): the last characters are a checksum, and an address always
ends in `d`. A recognizable prefix isn't proof of identity: people should still
check the whole address.

## Nostr keys

`vanityplate -coin npub -matching cafe.cafe` finds a Nostr public key starting
and ending with `cafe` (`npub1cafe…cafe`) and prints its `nsec`: import that
into your Nostr client (Damus, Amethyst, Primal, a browser extension, …). Keep
the `nsec` secret: it's your whole Nostr identity.

An npub is the public key itself, so there's no hashing at all: ~40 G npubs/s
on an RTX 5080, about 30 seconds for 8 characters after `npub1`, 15 minutes for
9, 8 hours for 10. Characters `0-9 a-z` without `1 b i o`, `_` = any. The
last 6 characters are a checksum and the 7th from the end can only be `q` or
`s`, so an end pattern of up to 7 characters needs a checksum for every key
(~14 G npubs/s, found in under a second). Longer ones run at full speed.

## Building

One set of sources (`Source/src/`), one build script per system:

- Windows: `Source/Win/build.sh` (Git Bash, MSVC + CUDA 13) builds
  `Release/Win/vanityplate.exe`. The MSVC and Windows SDK versions at the top of
  the script may need adjusting to yours.
- Linux: `Source/Linux/build.sh` (bash, CUDA 13 + g++) builds
  `Release/Linux/vanityplate`.

Both build for sm_75 … sm_120 with the same GPU code, and put `verify.py` next
to the program. Everything they need is included, also the 21 UltrafastSecp256k1
files they use (`third_party/`).

`Source/src/precomp.cpp`, the table of multiples of G the GPU's start points are
built from, is generated by `Source/tools/gen_precomp.py` (plain Python, no
packages): run it and compare if you'd like to check the table. The same goes
for `Source/src/field_ptx.cuh`, the secp256k1 field multiply used on RTX 50xx
(sm_120), from `Source/tools/gen_field_ptx.py`.

## Status

Started life as an experiment in swapping profanity2's
secp256k1 math for UltrafastSecp256k1's. Then one thing led to another, and here we are.

A hobby project, shared as is: no support, no guarantees, use at your own
risk.

## Credits

Built by zeroxbee together with Claude (Anthropic). Inspired by profanity2's
split-key design; secp256k1 field arithmetic and hash160 from
UltrafastSecp256k1. Details and licenses: [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

And it went both ways: our register-only CUDA hash160 went back upstream.
UltrafastSecp256k1 [merged it](https://github.com/shrec/UltrafastSecp256k1/commit/d86d3bbf16eb5c2b084cb76df4056334c268d1de)
(3.4x faster per 33-byte hash in their benchmark), ported it to OpenCL and
Metal, and lists VanityPlate among its
[adopters](https://github.com/shrec/UltrafastSecp256k1/blob/main/docs/ADOPTERS.md).

## License

Copyright (C) 2026 zeroxbee. VanityPlate is free software: you can redistribute it
and/or modify it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version. It is distributed WITHOUT ANY WARRANTY;
see [LICENSE](LICENSE) for the full text.

In short: use it, study it, change it. If you share a modified version, or let
people use one over a network, you share its source under the same license.
The included UltrafastSecp256k1 files keep their own MIT license
([THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)).
