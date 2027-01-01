# Build and frontend verification

## Profile workspace reuse and CUDA batching · 2027-01-02

The CPU-only build passed 9/9 CTest cases on Apple Silicon. The Ubuntu
build with GCC 14.3, CUDA 13.2 and an RTX A5000 passed 14/14. The CUDA
integration test checks shorter sequence lengths of 31, 32, 63, 64, 255
and 256 in separate inputs, with CPU and CUDA byte comparisons and
per-pair verification. The scheduler tests cover single pairs above the
64 MiB staging target that still fit the device budget.

The Balifam timing and accuracy tables in the README cover earlier code.
The full comparison for these changes is pending.

## Protein alignment build · 2027-01-01

| Host | Build | CTest |
|---|---|---:|
| macOS, Apple Silicon | Apple Clang 21, CPU only | 9/9 |
| Ubuntu, i9-14900K | GCC 13.3, CPU only, `-march=x86-64-v3` | 9/9 |
| Ubuntu, RTX A5000 | GCC 14.3, CUDA 13.2.51, SM 86 | 14/14 |

The macOS build also produced identical `tiny3.fa` alignments from both
executable names. The two Ubuntu builds passed all 98 checks in
`backend_contract --suite quick`, including the AVX2 and scalar comparisons.

The [first GCC 15.2 run](https://github.com/liushuotong/muscle_gpu/actions/runs/53041312644)
failed two bitwise comparisons. We reproduced both failures on GCC 13.3 by
compiling the scalar recurrences and consistency updates for x86-64-v3 with
`-ffp-contract=fast`. Rebuilding those files with `-ffp-contract=off` restored
bitwise agreement. AVX2 builds now apply this flag to the entire CPU core.
This preserves separate rounding of multiplication and addition in both
implementations. The checks still require exact agreement on all 121 length
pairs and after each of three consistency rounds.

## Historical frontend verification · 2026-10-08

The new frontend was compiled and smoke-checked independently of the historical performance results.

- Local macOS CPU-only build: `muscle` and `muscle_gpu` compiled, CTest 9/9 passed, tiny3 output byte-identical using the same original `-align/-output/-threads` arguments. `muscle_gpu` visibly reported CPU fallback because CUDA was not compiled in.
- RTX A5000 CUDA build: `muscle_gpu` compiled with two build workers. Running tiny3 with `-align`, `-output`, `-threads 2`, `-perturb 1`, `-randseed 1`, and a diagnostic trace, without `-backend gpu`, produced three `cuda-pair-v1` commit records and no commit fallback. Output was byte-identical to explicit `-backend cpu` through the same executable.
- Target-host `muscle_gpu` SHA-256: `43156e05e1b18c3fcd23cfb52e697403f468d4d477b0321144ff8d7d3530b403`.

This verifies default dispatch and the minimal frontend integration. It does not establish exhaustive compatibility across all commands, GPU quality on long/plant-family inputs, or a newly measured performance result. CUDA recurrence code was not changed during release preparation.

2026-10-08 Super5 extension: default `muscle_gpu -super5 BB11001` actually submitted CUDA pairs and matched the original CPU output; explicit 1MiB resource fallback also matched. Super4 smoke matched with GPU verification. See SUPER5.md for scope and the original EACluster reproducibility limit. Super5 speed measurements have separate recorded binary identities; subsequent help-text/CMake-test edits do not change posterior code but produce a new executable hash.
