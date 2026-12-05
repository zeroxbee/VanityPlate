#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 zeroxbee
# Build vanityplate (every coin in one binary) on Linux.
# Requires: nvcc + a supported g++ in PATH, and the vendored UltrafastSecp256k1.
# Source/Linux/build.sh: sources in ../src (shared with Source/Win), the vendored
# library in ../../third_party, output ../../Release/Linux/vanityplate (+ verify.py).
# Same layout in the repo and in the public copy.
set -e

cd "$(dirname "$0")"

SRC="../src"
OUTDIR="../../Release/Linux"

# Vendored library (see third_party/README.md).
ULTRA="../../third_party/UltrafastSecp256k1"
[ -d "${ULTRA}" ] || { echo "third_party/UltrafastSecp256k1 not found"; exit 1; }
ULTRA_CUDA="${ULTRA}/cuda/include"
ULTRA_INC="${ULTRA}/include"
ULTRA_CPU_INC="${ULTRA}/cpu/include"
ULTRA_CPU_SRC="${ULTRA}/cpu/src"

# Fused-step group half-size H (2H+1 keys per step) — override: bash build.sh 128
GROUP_HALF=${1:-256}

# Patch shared types.h with the desired group half-size (matches Windows build).
sed -i "s/^#define VANITY_GROUP_HALF [0-9]*/#define VANITY_GROUP_HALF ${GROUP_HALF}/" ${SRC}/types.h

echo "=== Building vanityplate $(grep -o '"[0-9.]*"' ${SRC}/version.h | tr -d '"') (GROUP_HALF=${GROUP_HALF}) ==="
echo "nvcc: $(nvcc --version 2>&1 | tail -1)"
echo "g++:  $(g++ --version 2>&1 | head -1)"
echo ""

mkdir -p obj

# Fat binary: same arch list as Windows for kernel identity.
ARCHS=${ARCHS:-"sm_75 sm_80 sm_86 sm_89 sm_120"}
ARCH_FLAGS=""
for A in ${ARCHS}; do
    CC=${A#sm_}
    ARCH_FLAGS="${ARCH_FLAGS} -gencode arch=compute_${CC},code=sm_${CC}"
done
LAST_CC=$(echo ${ARCHS} | tr ' ' '\n' | sort -t_ -k2n | tail -1 | sed 's/sm_//')
ARCH_FLAGS="${ARCH_FLAGS} -gencode arch=compute_${LAST_CC},code=compute_${LAST_CC}"

# nvcc options for .cu files (CUDA kernels). Same flags as Windows, minus the
# MSVC __int128 defines (GCC has a real __int128). Device code is identical.
cat > obj/nvcc_cuda_opts.txt << EOF
${ARCH_FLAGS}
-O3
--use_fast_math
-Xptxas=-O3
--expt-relaxed-constexpr
-std=c++17
--allow-unsupported-compiler
${NVCC_EXTRA}
EOF

# nvcc options for .cpp files (pure C++, no device code)
cat > obj/nvcc_cpp_opts.txt << EOF
-O2
-std=c++17
--allow-unsupported-compiler
${NVCC_EXTRA}
EOF

echo "[1/7] Compiling kernels.cu..."
nvcc --options-file obj/nvcc_cuda_opts.txt -I${SRC} -I${ULTRA_CUDA} -I${ULTRA_INC} -c ${SRC}/kernels.cu -o obj/kernels.o

echo "[1b/7] Compiling kernels_ed.cu (ed25519: Monero)..."
nvcc --options-file obj/nvcc_cuda_opts.txt -I${SRC} -c ${SRC}/kernels_ed.cu -o obj/kernels_ed.o

echo "[1b2/7] Compiling kernels_xmr_end.cu (ed25519: Monero end patterns)..."
nvcc --options-file obj/nvcc_cuda_opts.txt -I${SRC} -c ${SRC}/kernels_xmr_end.cu -o obj/kernels_xmr_end.o

echo "[1b3/7] Compiling kernels_onion.cu (ed25519: Tor v3 onion addresses)..."
nvcc --options-file obj/nvcc_cuda_opts.txt -I${SRC} -c ${SRC}/kernels_onion.cu -o obj/kernels_onion.o

echo "[1c/7] Compiling kernels_sol.cu (ed25519: Solana)..."
nvcc --options-file obj/nvcc_cuda_opts.txt -I${SRC} -c ${SRC}/kernels_sol.cu -o obj/kernels_sol.o

echo "[1d/7] Compiling kernels_seed_end.cu (ed25519: end patterns)..."
nvcc --options-file obj/nvcc_cuda_opts.txt -I${SRC} -c ${SRC}/kernels_seed_end.cu -o obj/kernels_seed_end.o

echo "[2/7] Compiling dispatcher.cu..."
nvcc --options-file obj/nvcc_cuda_opts.txt -I${SRC} -I${ULTRA_CUDA} -I${ULTRA_INC} -I${ULTRA_CPU_INC} -c ${SRC}/dispatcher.cu -o obj/dispatcher.o

echo "[3/7] Compiling main.cpp..."
nvcc --options-file obj/nvcc_cpp_opts.txt -I${SRC} -c ${SRC}/main.cpp -o obj/main.o

echo "[4/7] Compiling mode.cpp..."
nvcc --options-file obj/nvcc_cpp_opts.txt -I${SRC} -c ${SRC}/mode.cpp -o obj/mode.o

echo "[5/7] Compiling precomp.cpp..."
nvcc --options-file obj/nvcc_cpp_opts.txt -I${SRC} -c ${SRC}/precomp.cpp -o obj/precomp.o

echo "[5b/7] Compiling the frontend (app, pattern, keygen) and the check module (src/verify/)..."
for f in app pattern keygen; do
    nvcc --options-file obj/nvcc_cpp_opts.txt -I${SRC} -c ${SRC}/${f}.cpp -o obj/${f}.o
done
for f in bignum hash secp256k1 ed25519 encode bip39 coins; do
    nvcc --options-file obj/nvcc_cpp_opts.txt -I${SRC} -c ${SRC}/verify/${f}.cpp -o obj/verify_${f}.o
done

# CPU worker + UltrafastSecp256k1 CPU sources — compiled with g++.
# -mavx2 -mbmi2 -madx -msse4.1 matches MSVC /arch:AVX2 (which bundles BMI2/ADX).
# SHA-NI and AVX-512 are enabled per-function via __attribute__((target(...)))
# in hash_accel.cpp and keccak_avx512.hpp, so the binary stays runtime-adaptive.
CPU_FLAGS="-O2 -std=c++17 -fPIC -mavx2 -mbmi2 -madx -msse4.1"

echo "[6/7] Compiling cpu_worker.cpp + field.cpp + field_asm.cpp + hash_accel.cpp + keccak256.cpp (g++)..."
g++ ${CPU_FLAGS} -I${SRC} -I${ULTRA_CPU_INC} -I${ULTRA_INC} -c ${SRC}/cpu_worker.cpp         -o obj/cpu_worker.o
g++ ${CPU_FLAGS} -I${SRC} -I${ULTRA_CPU_INC} -I${ULTRA_INC} -c ${ULTRA_CPU_SRC}/field.cpp      -o obj/field.o
g++ ${CPU_FLAGS} -I${SRC} -I${ULTRA_CPU_INC} -I${ULTRA_INC} -c ${ULTRA_CPU_SRC}/field_asm.cpp  -o obj/field_asm.o
g++ ${CPU_FLAGS} -I${SRC} -I${ULTRA_CPU_INC} -I${ULTRA_INC} -c ${ULTRA_CPU_SRC}/hash_accel.cpp -o obj/hash_accel.o
g++ ${CPU_FLAGS} -I${SRC} -I${ULTRA_CPU_INC} -I${ULTRA_INC} -c ${ULTRA_CPU_SRC}/keccak256.cpp  -o obj/keccak256.o

echo "[7/7] Assembling field_asm_x64_gas.S (gcc)..."
gcc -c ${ULTRA_CPU_SRC}/field_asm_x64_gas.S -o obj/field_asm_x64_gas.o

# Extra nvcc flags (NVCC_EXTRA=-DVANITY_DEBUG_HITS) and output path can be
# overridden from the environment, same convention as Windows (OUTNAME=path).
if [ -n "${OUTNAME}" ]; then
    OUTPATH="${OUTNAME}"
elif [ "${GROUP_HALF}" = "256" ]; then
    OUTPATH="${OUTDIR}/vanityplate"
else
    OUTPATH="${OUTDIR}/vanityplate_h${GROUP_HALF}"
fi

mkdir -p "$(dirname "${OUTPATH}")"

echo "[LINK] Linking ${OUTPATH}..."
nvcc --allow-unsupported-compiler -o ${OUTPATH} \
    obj/kernels.o obj/kernels_ed.o obj/kernels_xmr_end.o obj/kernels_onion.o obj/kernels_sol.o obj/kernels_seed_end.o obj/dispatcher.o obj/main.o obj/mode.o obj/precomp.o \
    obj/app.o obj/pattern.o obj/keygen.o \
    obj/verify_bignum.o obj/verify_hash.o obj/verify_secp256k1.o obj/verify_ed25519.o obj/verify_encode.o obj/verify_bip39.o obj/verify_coins.o \
    obj/cpu_worker.o obj/field.o obj/field_asm.o obj/hash_accel.o obj/keccak256.o obj/field_asm_x64_gas.o \
    -cudart static -lpthread

# The stand-alone checker goes next to the binary (what users get in Release/Linux).
cp ../verify.py "$(dirname "${OUTPATH}")/verify.py"

echo ""
echo "=== Build complete: ${OUTPATH} ==="
ls -la ${OUTPATH}
