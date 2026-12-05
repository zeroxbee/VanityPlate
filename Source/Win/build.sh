#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 zeroxbee
# Build vanityplate.exe (every coin in one exe) on Windows: run from Git Bash or MSYS2.
# Requires: nvcc in PATH, MSVC cl.exe (paths below).
# Source/Win/build.sh: sources in ../src (shared with Source/Linux), the vendored
# library in ../../third_party, output ../../Release/Win/vanityplate.exe (+ verify.py).
set -e

cd "$(dirname "$0")"
SRC="../src"
OUTDIR="../../Release/Win"

# Find cl.exe — VS2022 Community
MSVC_VER="14.44.35207"
# MSVC_BIN uses forward-slash MSYS2/bash PATH format (/c/...) for PATH export.
# All other paths use Windows format (C:/...) for cl.exe and nvcc -I/-L flags.
MSVC_BIN="/c/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/${MSVC_VER}/bin/Hostx64/x64"
MSVC_ROOT="C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/${MSVC_VER}"
MSVC_INC="${MSVC_ROOT}/include"
MSVC_LIB="${MSVC_ROOT}/lib/x64"
WINSDK_VER="10.0.26100.0"
WINSDK_UCRT="C:/Program Files (x86)/Windows Kits/10/Include/${WINSDK_VER}/ucrt"
WINSDK_UM="C:/Program Files (x86)/Windows Kits/10/Include/${WINSDK_VER}/um"
WINSDK_SHARED="C:/Program Files (x86)/Windows Kits/10/Include/${WINSDK_VER}/shared"
WINSDK_LIB_UCRT="C:/Program Files (x86)/Windows Kits/10/Lib/${WINSDK_VER}/ucrt/x64"
WINSDK_LIB_UM="C:/Program Files (x86)/Windows Kits/10/Lib/${WINSDK_VER}/um/x64"

export PATH="${MSVC_BIN}:${PATH}"

# Set INCLUDE/LIB for cl.exe
export INCLUDE="${MSVC_INC};${WINSDK_UCRT};${WINSDK_UM};${WINSDK_SHARED}"
export LIB="${MSVC_LIB};${WINSDK_LIB_UCRT};${WINSDK_LIB_UM}"

# The UltrafastSecp256k1 files we use, vendored (see third_party/README.md).
# They come from the OLD fast variant: the newer library's portable __int128
# fallbacks cost ~15% GPU throughput; the old one's native __int128 works in nvcc.
ULTRA="../../third_party/UltrafastSecp256k1"
[ -d "${ULTRA}" ] || { echo "third_party/UltrafastSecp256k1 not found"; exit 1; }
ULTRA_CUDA="${ULTRA}/cuda/include"
ULTRA_INC="${ULTRA}/include"
ULTRA_CPU_INC="${ULTRA}/cpu/include"
ULTRA_CPU_SRC="${ULTRA}/cpu/src"

# Fused-step group half-size H (2H+1 keys per step) — override with: bash build.sh 128
GROUP_HALF=${1:-256}

# Patch types.h with the desired group half-size
sed -i "s/^#define VANITY_GROUP_HALF [0-9]*/#define VANITY_GROUP_HALF ${GROUP_HALF}/" ${SRC}/types.h

echo "=== Building vanityplate $(grep -o '"[0-9.]*"' ${SRC}/version.h | tr -d '"') (GROUP_HALF=${GROUP_HALF}) ==="
echo "nvcc: $(nvcc --version 2>&1 | tail -1)"
echo "cl:   $(cl.exe 2>&1 | head -1)"
echo ""

mkdir -p obj

# Fat binary: pre-compiled SASS for Turing through Blackwell, plus PTX
# fallback for newer arches (JIT-compiled by the driver at runtime).
# Override per-arch with: ARCHS="sm_86" bash build.sh
ARCHS=${ARCHS:-"sm_75 sm_80 sm_86 sm_89 sm_120"}
ARCH_FLAGS=""
for A in ${ARCHS}; do
    CC=${A#sm_}
    ARCH_FLAGS="${ARCH_FLAGS} -gencode arch=compute_${CC},code=sm_${CC}"
done
# PTX fallback uses the highest-numbered compute_ so future arches JIT-compile.
LAST_CC=$(echo ${ARCHS} | tr ' ' '\n' | sort -t_ -k2n | tail -1 | sed 's/sm_//')
ARCH_FLAGS="${ARCH_FLAGS} -gencode arch=compute_${LAST_CC},code=compute_${LAST_CC}"

# nvcc options for .cu files (CUDA kernels)
cat > obj/nvcc_cuda_opts.txt << EOF
${ARCH_FLAGS}
-O3
--use_fast_math
-Xptxas=-O3
--expt-relaxed-constexpr
-std=c++17
--allow-unsupported-compiler
-Xcompiler=/D__int128=__int64
-Xcompiler=/D__uint128_t=__int64
${NVCC_EXTRA}
EOF

# nvcc options for .cpp files (pure C++, no device code)
cat > obj/nvcc_cpp_opts.txt << EOF
-O2
-std=c++17
--allow-unsupported-compiler
${NVCC_EXTRA}
EOF

echo "[1/7] Compiling kernels.cu (nvcc + cl.exe)..."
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

echo "[2/7] Compiling dispatcher.cu (nvcc + cl.exe)..."
nvcc --options-file obj/nvcc_cuda_opts.txt -I${SRC} -I${ULTRA_CUDA} -I${ULTRA_INC} -I${ULTRA_CPU_INC} -c ${SRC}/dispatcher.cu -o obj/dispatcher.o

echo "[3/7] Compiling main.cpp (nvcc + cl.exe)..."
nvcc --options-file obj/nvcc_cpp_opts.txt -I${SRC} -c ${SRC}/main.cpp -o obj/main.o

echo "[4/7] Compiling mode.cpp (nvcc + cl.exe)..."
nvcc --options-file obj/nvcc_cpp_opts.txt -I${SRC} -c ${SRC}/mode.cpp -o obj/mode.o

echo "[5/7] Compiling precomp.cpp (nvcc + cl.exe)..."
nvcc --options-file obj/nvcc_cpp_opts.txt -I${SRC} -c ${SRC}/precomp.cpp -o obj/precomp.o

echo "[5b/7] Compiling the frontend (app, pattern, keygen) and the check module (src/verify/)..."
for f in app pattern keygen; do
    nvcc --options-file obj/nvcc_cpp_opts.txt -I${SRC} -c ${SRC}/${f}.cpp -o obj/${f}.o
done
for f in bignum hash secp256k1 ed25519 encode bip39 coins; do
    nvcc --options-file obj/nvcc_cpp_opts.txt -I${SRC} -c ${SRC}/verify/${f}.cpp -o obj/verify_${f}.o
done

# CPU worker + UltrafastSecp256k1 CPU sources — compiled with cl.exe for AVX2 + BMI2
SRC_WIN="${SRC//\//\\}"
ULTRA_CPU_INC_WIN="${ULTRA_CPU_INC//\//\\}"
ULTRA_INC_WIN="${ULTRA_INC//\//\\}"

cat > obj/cl_cpu_opts.txt << EOF
/nologo
/O2
/EHsc
/std:c++17
/arch:AVX2
/c
/I"${SRC_WIN}"
/I"${ULTRA_CPU_INC_WIN}"
/I"${ULTRA_INC_WIN}"
/Foobj\\
EOF

echo "[6/7] Compiling cpu_worker.cpp + field.cpp + hash_accel.cpp + keccak256.cpp (cl.exe AVX2)..."
cl.exe @obj/cl_cpu_opts.txt \
    "${SRC}/cpu_worker.cpp" \
    "${ULTRA_CPU_SRC}/field.cpp" \
    "${ULTRA_CPU_SRC}/field_asm.cpp" \
    "${ULTRA_CPU_SRC}/hash_accel.cpp" \
    "${ULTRA_CPU_SRC}/keccak256.cpp"

echo "[7/7] Assembling field_asm_x64.asm (ml64.exe)..."
MSYS2_ARG_CONV_EXCL="*" ml64.exe /nologo /c /Fo obj/field_asm_x64.obj "${ULTRA_CPU_SRC}/field_asm_x64.asm"

# Extra nvcc flags (e.g. NVCC_EXTRA=-DVANITY_DEBUG_HITS) and the output path can
# be set from the environment, e.g. for test builds that must not overwrite
# the release exe:  NVCC_EXTRA=-DVANITY_DEBUG_HITS OUTNAME=vanityplate_debug.exe
# (OUTNAME is a path, relative to this folder).
if [ -n "${OUTNAME}" ]; then
    OUTPATH="${OUTNAME}"
elif [ "${GROUP_HALF}" = "256" ]; then
    OUTPATH="${OUTDIR}/vanityplate.exe"
else
    OUTPATH="${OUTDIR}/vanityplate_h${GROUP_HALF}.exe"
fi
mkdir -p "$(dirname "${OUTPATH}")"

echo "[LINK] Linking ${OUTPATH}..."
nvcc --allow-unsupported-compiler -o "${OUTPATH}" \
    obj/kernels.o obj/kernels_ed.o obj/kernels_xmr_end.o obj/kernels_onion.o obj/kernels_sol.o obj/kernels_seed_end.o obj/dispatcher.o obj/main.o obj/mode.o obj/precomp.o \
    obj/app.o obj/pattern.o obj/keygen.o \
    obj/verify_bignum.o obj/verify_hash.o obj/verify_secp256k1.o obj/verify_ed25519.o obj/verify_encode.o obj/verify_bip39.o obj/verify_coins.o \
    obj/cpu_worker.obj obj/field.obj obj/field_asm.obj obj/hash_accel.obj obj/keccak256.obj obj/field_asm_x64.obj \
    -lcudart -lbcrypt

# The stand-alone checker goes next to the exe (what users get in Release/Win).
cp ../verify.py "$(dirname "${OUTPATH}")/verify.py"

echo ""
echo "=== Build complete: ${OUTPATH} ==="
ls -la "${OUTPATH}"
