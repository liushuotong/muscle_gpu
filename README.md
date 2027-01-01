# muscle_gpu

CPU and CUDA acceleration for protein multiple sequence alignment with MUSCLE5.
This independent GPLv3 fork of [Robert C. Edgar's MUSCLE](https://github.com/rcedgar/muscle)
keeps the MUSCLE command line and output formats. The main optimizations target
protein `-align`. Super5 uses a separate hybrid implementation.

## Project status · 2027-01-02

**Implemented.** Protein `-align` supports AVX2 with a scalar fallback, CUDA
Pair-HMM and consistency kernels, sparse expected-accuracy scoring and
parallel CPU profile alignment. The latest changes reuse profile buffers,
size CUDA batches by workspace demand and keep short Pair-HMM diagonals
in shared memory. Both executables build without CUDA.

**Verified.** The current [build tests](docs/FRONTEND_VALIDATION.md) passed
on Apple Silicon (9/9) and Ubuntu with an RTX A5000 (14/14). The January 2
changes are awaiting a full Balifam comparison.

**Earlier measurements.** In the January 1 benchmark of `9c277ac`
on [104 Balifam1000 inputs](docs/BENCHMARKS.md#balifam1000-validation),
both backends reproduced the previous fork (`0ddaf64`) byte for byte. Against
Bioconda MUSCLE 5.3, 95 inputs had identical aligned rows after matching
sequence IDs. SP and TC agreed to one decimal place on 103 inputs.

**Open issues.** Investigate the nine differences from Bioconda, test more
GPU architectures and resolve the [Super5 clustering variability](docs/SUPER5.md).
At 500, 700 and 1,000 sequences the GPU sweep covers 12 families. Matched
CPU and Bioconda results at those sizes cover one family.

## Build and run

Both builds produce `muscle` (CPU by default) and `muscle_gpu` (prefers CUDA
for `-align`, `-super5` and `-super4`, reports CPU fallback when unavailable).
They share the same optimized CPU implementation. You need CMake 3.18 or
later, a C++17 compiler and OpenMP. Install Python 3 to run the tests.

### CPU only

Run from the root of this repository.

```bash
cmake -S muscle -B build/cpu -DCMAKE_BUILD_TYPE=Release -DMUSCLE_CUDA=OFF
cmake --build build/cpu --parallel 4
ctest --test-dir build/cpu --output-on-failure
./build/cpu/muscle -align muscle/tests/fixtures/tiny3.fa -output tiny.cpu.afa -threads 2
```

### NVIDIA GPU

Use a CUDA toolkit compatible with the host compiler and driver. The example
targets the tested RTX A5000 (compute capability 8.6, CUDA 13.2.51). Set
`CMAKE_CUDA_ARCHITECTURES` to match your GPU. The CUDA tests require a device.

```bash
cmake -S muscle -B build/gpu -DCMAKE_BUILD_TYPE=Release \
  -DMUSCLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/gpu --parallel 4
ctest --test-dir build/gpu --output-on-failure
./build/gpu/muscle_gpu -align muscle/tests/fixtures/tiny3.fa -output tiny.gpu.afa -backend gpu
```

### Choose a backend

To compare the two backends in one build, use the same input and thread count.

```bash
./build/gpu/muscle_gpu -align proteins.fa -output cpu.afa -threads 8 -backend cpu
./build/gpu/muscle_gpu -align proteins.fa -output gpu.afa -threads 8 -backend gpu
cmp cpu.afa gpu.afa
```

For Super5 or a diversified alignment ensemble, keep the usual MUSCLE options.

```bash
./build/gpu/muscle_gpu -super5 proteins.fa -output proteins.super5.afa -threads 8
./build/gpu/muscle_gpu -align proteins.fa -diversified -replicates 10 -output ensemble.efa -threads 8
```

- `-backend gpu` requires CUDA. `-backend auto` currently selects the CPU.
  Nucleotide and Mega inputs use CPU routines.
- `-gpu_device N` selects a device. `-gpu_mem_mb N` bounds its workspace.
  `-gpu_verify` recomputes pairs for validation. Leave it off when timing.
- `-stage_trace FILE` records stages. `-cpu_batch` exercises the CPU batch
  implementation for regression testing.
- [Super5](docs/SUPER5.md) offloads selected Pair-HMM calculations to CUDA.
  Clustering decisions, traceback, consistency and profile alignment remain
  on the CPU. Multi-threaded EACluster can give different results across runs.

## Protein alignment benchmarks

The January 1 benchmark used eight physical efficiency cores on an i9-14900K.
CUDA runs also used an RTX A5000. The timings below belong to the
[benchmark build](docs/BENCHMARKS.md#exact-sparse-scoring-on-cpu-and-cuda).

### All 56 Balifam1000 families at 150 sequences each

Each method ran once per family. The median is across families. Total time
includes process startup and transfers.

| Implementation | Median per family | Total time | Mean SP | Mean TC |
|---|---:|---:|---:|---:|
| Bioconda MUSCLE 5.3 | 14.61 s | 1,732.32 s | 90.37% | 65.52% |
| This fork, CPU | 1.80 s | 180.54 s | 90.37% | 65.52% |
| This fork, CUDA | 1.00 s | 65.61 s | 90.37% | 65.52% |

Both backends finished faster than Bioconda on all 56 inputs in this pass.
CUDA finished faster than this fork's CPU implementation on 46 of 56.

### Three Balifam100 families selected for long CPU runtimes

| Implementation | Total wall time | Peak host RSS | Peak GPU memory |
|---|---:|---:|---:|
| Bioconda MUSCLE 5.3 | 388.05 s | 557.2 MiB | – |
| This fork, CPU | 29.97 s | 476.8 MiB | – |
| This fork, CUDA | 7.72 s | 514.4 MiB | 854 MiB |

Totals sum one run per family for Bioconda and per-family medians of three
runs for this fork. All three had the same SP and TC scores on these families.
Both optimized backends reproduced the alignments from commit `0ddaf64`
byte for byte. The Bioconda output for PF13378.100 differed in row order.

For short jobs, CUDA startup can dominate. On 27 families from HOMSTRAD,
MattBench and SISYPHUS, median runtime improved over the previous version
on 26 families for CPU and 18 for CUDA. See the [protocol and limitations](docs/BENCHMARKS.md#exact-sparse-scoring-on-cpu-and-cuda),
[per-run timings](docs/benchmarks/paired_protein_runs.tsv) and
[repeat comparisons](docs/benchmarks/paired_stability.tsv).

## How protein alignment works

1. [Pair-HMM](muscle/src/mpcflat.cpp) computes residue match scores with
   [AVX2](muscle/src/avxpair.cpp), scalar CPU code or [CUDA](muscle/src/gpu/pair_backend_cuda.cu).
2. [Sparse scoring](muscle/src/gpu/exact_posterior.cpp) computes expected
   accuracy and stores retained probabilities in compressed sparse rows.
3. [CPU](muscle/src/consflat.cpp) or [CUDA](muscle/src/gpu/consistency.cu)
   consistency updates the probabilities on the same set of residue pairs.
4. [Profile alignment](muscle/src/buildpostflat.cpp) splits independent rows
   across CPU threads and retains the original traceback order.

### Exact sparse scoring on CPU and CUDA

Standalone protein `-align` shares a host scorer on both backends. Each positive
cell extends the best score in a strictly earlier row and column. A Fenwick tree
keeps prefix maxima. Descending updates within a row prevent a residue from
matching twice. Zero gap costs make zero-valued diagonals redundant for the
score. The original host exponential, log cutoff, final probability cutoff,
normalization and FP32 candidate addition are retained. The final probability
cutoff applies **after** scoring. Profile traceback still uses the original
dense recurrence and tie order.

On supported x86-64 CPU builds (GCC or Clang on Linux), the executable
detects AVX2 at run time. Eight independent anti-diagonal cells share vector
instructions with the original polynomial coefficients, cutoffs and right-nested
log additions. The CPU stores the match plane and rolling state diagonals.
A scalar implementation handles short sequences and other architectures.
Both CPU paths reuse worker buffers and construct sparse rows directly.
For consistency, eight adjacent destination columns can share a vector
instruction. Each column still sees one multiply followed by one add in the
original order. The compact transpose keys require both local residue indices
and per-pair entry indices to fit in 16 bits. Larger jobs use the full-width
indexed path. No sequence is truncated.

The indexed consistency loop and disjoint profile rows now work on CPU as well
as in CUDA runs. CUDA uses rolling anti-diagonals and one match plane, keeps
immutable input tables within an alignment, and returns warp-compacted scores
to a reusable host buffer. A small directory restores warp order even across
job boundaries. Dense transfer remains available for full buffers and diagnostics.
The CUDA consistency graph stores global column IDs and one reverse index
per edge. Each result retains the original sum order across both rounds.

`-gpu_mem_mb` limits the device workspace in each phase. A CUDA context also
needs memory. Out-of-budget graphs use indexed CPU consistency. `-gpu_verify`
compares compact transfer with dense scores, checks sparse EA and CSR bitwise
against dense host processing on the same GPU scores, applies the existing
CPU pair comparison tolerances, and checks final CUDA consistency values
bitwise against CPU. The original CPU batch option remains available for
regression tests. Super5 has a separate algorithm and its clustering limitations
still apply.

## License and attribution

This fork is distributed under [GNU GPLv3](LICENSE). See the [modification notice](NOTICE.md) and [third-party notices](THIRD_PARTY_NOTICES.md). Upstream copyrights and notices are retained. When distributing binaries, also provide the corresponding source and build scripts under the applicable GPL terms. No claim of upstream endorsement is made.

Please cite the original method when using this software.

Robert C. Edgar (2022). *Muscle5: High-accuracy alignment ensembles enable unbiased assessments of sequence homology and phylogeny*. Nature Communications 13, 6968. [DOI: 10.1038/s41467-022-34630-w](https://doi.org/10.1038/s41467-022-34630-w).

The [upstream source](https://github.com/rcedgar/muscle) was supplied as an archive without Git history. [NOTICE.md](NOTICE.md) records its provenance and the changes made in this fork.
