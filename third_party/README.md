# third_party

`UltrafastSecp256k1/` holds the 21 files of UltrafastSecp256k1
(https://github.com/shrec/UltrafastSecp256k1, MIT, see its `LICENSE`) that the
build actually uses, in the library's own folder layout, from commit
`552f86dd797d6e321a8a498f6fc164a1c605167f` (2026-03-18, the "OLD" fast variant
with native `__int128` in add_cc):

- GPU (kernels.cu, dispatcher.cu): `cuda/include/` secp256k1.cuh,
  secp256k1_32_hybrid_final.cuh, ptx_math.cuh, gen_table_w8.cuh, gpu_compat.h,
  hash160.cuh; `include/secp256k1/types.hpp`
- CPU worker (`-c`): `cpu/include/secp256k1/` types, config, field, field_asm,
  detail/arith64, hash_accel, sha256, coins/keccak256 headers; `cpu/src/`
  field.cpp, field_asm.cpp, field_asm_x64.asm (Windows / MASM),
  field_asm_x64_gas.S (Linux / GAS, same code), hash_accel.cpp, keccak256.cpp

One local change: `cuda/include/hash160.cuh` has RIPEMD-160 fully unrolled
(much faster for the Bitcoin-family coins). `UltrafastSecp256k1-local.patch`
is that change as a diff against the commit above.

(Found with the compilers: nvcc -M for the .cu files, cl /showIncludes for the
CPU sources. If the build starts including another file of the library, add it
here in the same layout.)
