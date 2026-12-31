# Protein alignment benchmarks

## Exact sparse scoring on CPU and CUDA

The January 1, 2027 evaluation used the protein `-align` implementation in
[9c277ac](https://github.com/liushuotong/muscle_gpu/commit/9c277acbd01bb4fb2d4164f7b9b099d3fa0e89e2)
and the same CPU mask (16,18,20,22,24,26,28,30, eight physical
efficiency cores on an i9-14900K). GPU runs also used an RTX A5000. The CPU mode
of the CUDA-enabled executable ran without device work. A separate CPU-only
build was checked for correctness. The GPU to CPU comparison includes the extra
hardware. Compare CPU to CPU and GPU to GPU for implementation speedups.

The timings predate the build change that disables floating-point contraction
in scalar code on AVX2 builds. The benchmark used GCC 14.3 targeting x86-64-v2
with CUDA 13.2.51. See [build verification](FRONTEND_VALIDATION.md).

### Balifam1000 validation

We sampled [Balifam1000](https://github.com/rcedgar/balifam/tree/f2a46ac425834b4acecce7e0d7cd1439090ffca2/balifam1000)
from the same revision as Balifam100. Each sample retained all reference rows.
For each family we shuffled the remaining IDs with Python `random.Random(20270101)`,
took the prefix needed to reach each size, then restored input order. The
samples are nested. The 104 inputs below come from 56 distinct families.

| Panel | Inputs | Both backends byte-identical to 0ddaf64 | Same bytes as Bioconda 5.3 | Same rows by ID as Bioconda | Same SP and TC as Bioconda |
|---|---:|---:|---:|---:|---:|
| 56 families × 150 sequences | 56 | 56 | 32 | 50 | 56 |
| 12 of those families × 50, 100, 200 and 300 sequences | 48 | 48 | 24 | 45 | 47 |

Rows were compared with all gap positions retained. Scores use T-Coffee's
one-decimal percentages on the projected reference positions. At 150 sequences
the aligned rows differed from Bioconda for PF00150, PF00224, PF00343,
PF02836, PF07679 and PF13378. In the other panel, PF00505 and PF02878
differed at 200 sequences and PF07679 at 300. Only PF00505 at 200 had a
score difference (SP 98.5% for Bioconda and 99.0% for both backends,
TC 93.9% for all three).

The [56-family timing comparison](../README.md#all-56-balifam1000-families-at-150-sequences-each)
uses one fresh process per method and input with `-align`, `-threads 8`,
`-perturb 0 -randseed 1 -perm none` and explicit CPU or GPU selection in the
fork. Each family contributes equally to the mean SP and TC. This single
pass does not assess run-to-run variation.

The 12-family panel includes PF00009, PF00018, PF00037, PF02878, PF07679,
PF14604, PF00084, PF00505, PF00051, PF09173, PF14497 and PF00970.
The last seven were sampled across mean length ranks among remaining
families with at most 50 references and mean length at most 110 residues
at 300 sequences. At 500, 700 and 1,000 sequences only PF00037 has matched
data for the three MUSCLE configurations. These larger inputs are excluded
from the 104-input comparison.

### Balifam100 and cross-dataset measurements

**Inputs and measurements.** Cases PF00625.100, PF13378.100 and PF13561.100
were selected for an unmodified 0ddaf64 CPU runtime of 60–300 seconds. The
original 12-case panel was screened first and the next two cases came from
the same [Balifam100 revision](https://github.com/rcedgar/balifam/tree/f2a46ac425834b4acecce7e0d7cd1439090ffca2/balifam100).
The additional GPU workload was PF02878.1000, run with ordinary `-align` on
1,004 sequences including four reference rows. It has its own comparison,
separate from the three CPU-selected families. In that GPU comparison,
`large` used the first shared sparse implementation and `r2` and `r3` used
the final build. The GPU arithmetic was unchanged.

For each run we used one fresh process and a 300-second limit. The elapsed
time includes initialization, transfers and output. Host memory is the peak
RSS reported by GNU time, not an aggregate of simultaneous descendants.
Device memory is process-level NVML usage sampled about every 4 ms and
includes the CUDA context. Report peak memory across families, sum the
family times, and average family scores with equal weight. Monitor and
test scripts used separate cores. The screening times are kept separate
from the matched MUSCLE 5.3 comparison. CPU and GPU runs used eight requested
threads, `-perturb 0 -randseed 1 -perm none`, default consistency and refinement.
The FAMSA 2.4.1 control includes both seven and eight requested workers on
the same eight CPUs. With eight workers more than eight threads were observed,
and elapsed time was sensitive to scheduling. Report both settings. Do not
infer a general FAMSA slowdown from the oversubscribed runs.

**Scoring.** The design follows the SP and TC comparisons in
[FAMSA2](https://doi.org/10.1038/s41587-026-03095-3) and the comparison of
ensemble replicates in [MUSCLE5](https://doi.org/10.1038/s41467-022-34630-w).
These are different inputs and hardware from those papers. For Balifam,
validate all identifiers and ungapped sequences, then project both reference
and predicted alignments onto identical reference residue ordinals. Only
uppercase reference positions are scored. Drop all-gap columns after masking.
Use T-Coffee 13.46.2.7c9e712d `-other_pg aln_compare -al1 reference.fa -al2
prediction.fa -compare_mode sp` and `-compare_mode tc`. T-Coffee prints one
decimal place. Independent pair and column counts were cross-checked with
QScore. Programs with restrictive FASTA parsers used short reversible
identifiers, restored before scoring. A separate comparison of seven supplied
BAliBASE examples used 16 stratified replicates per example (four guide-tree
permutations by four seeds). Compare complete EFA bytes to the prior fork.
Those examples and Balifam share the BAliBASE source.

**Generalization check.** Three separate benchmarks from the University of
Illinois evaluation project were used, with nine alignments each from
[HOMSTRAD](https://publish.illinois.edu/msaevaluation/homstrad-benchmark-alignment-files/),
[MattBench](https://publish.illinois.edu/msaevaluation/mattbench-protein-benchmark-alignment-files/)
and [SISYPHUS](https://publish.illinois.edu/msaevaluation/reference-alignments/).
Rank each source by sum of pairwise length products, break ties by filename,
and sample nine equally spaced ranks including both ends. Remove gaps from
input and retain full reference alignments. All 27 cases were run in three
shuffled passes, including fresh-process overhead. Use ratios of per-family
median times. The CPU was faster on 26 of 27 and GPU on 18 of 27 compared
with the respective previous backends. For 22 CPU cases and eight GPU cases
it was faster in every paired repeat. The remaining differences include
startup-dominated cases. Every candidate CPU and GPU alignment in the 162
timed runs matched the previous fork byte for byte.

The code also passed exact checks against 0ddaf64 on 25 Balifam100 cases
(the prior 17, the two added workload cases and six further cases in
published ID order), plus the separate GPU Balifam1000 case. Across the
three CPU-selected families, comparison with the official Bioconda MUSCLE
5.3 executable showed the same aligned residues and gaps after matching
IDs. PF13378.100 differed in row order. In the cross-dataset panel
HOMSTRAD gpdh also differed in row order from that official executable.
These are sample-level results, not a proof for all inputs or compilers.

For a separate engineering check, 300 records each were sampled from
[FAMSA v2.4.1's LRR and hemopexin files](https://github.com/refresh-bio/FAMSA/tree/v2.4.1/test)
using Python Random(20270101) in file order followed by a shuffle. Neither
file was used as ground truth. This is not the full extHomFam benchmark.

**Reading the tables.** In the [per-run measurements](benchmarks/paired_protein_runs.tsv),
`original` is Bioconda MUSCLE 5.3. The `old_cpu` and `old_gpu` rows refer to
[0ddaf64](https://github.com/liushuotong/muscle_gpu/commit/0ddaf64b7593a982322f6906a28c03e2535ce8b4).
The `cpu` and `gpu` rows use this fork. The `reference_bytes_equal` column
compares output bytes to the previous fork (CPU for Balifam100 and GPU for
PF02878.1000). SP and TC compare against the curated reference alignment.
In the [paired stability table](benchmarks/paired_stability.tsv), each
factor is the median time for the base divided by the median time for the
new method on the same family. Values above one indicate a speedup.

In the three long CPU-selected cases, the sum of per-family median times
over three final runs was 29.97 s on CPU and 7.72 s on GPU. The corresponding
single-pass official MUSCLE 5.3 total was 388.05 s. Across the three independent
benchmarks, official MUSCLE 5.3 and both optimized modes had the same average
SP (75.54%) and TC (45.34%). The supplementary controls included MAFFT auto,
Kalign 3.4.0, Clustal Omega and MUSCLE 3, each timed once. T-Coffee regressive
mode failed during guide-tree construction and was excluded.

## Historical results

The following experiments used earlier builds and datasets. Their times are specific to each experiment.

### Preliminary benchmark record (2026-10-08)

Inputs: bundled BAliBASE-family examples in `muscle/test_data/fa/`. The MUSCLE5 paper evaluates protein accuracy on BAliBASE; these seven bundled examples are a small subset, not a replication of its complete benchmark or structural-quality evaluation.

Hardware: Intel Core i9-14900K, 32 logical CPUs; NVIDIA RTX A5000 24 GB. Shared server, with existing `hmmsearch` jobs and load averages around 19–21 during thread screening/comparison. No affinity, isolation or uncontrolled-CPU-concurrency baseline was used.

Toolchain: historical CUDA 13.2.51, architecture sm_86, CPU and GPU host compilation using conda GCC 14.3. Historical executable `build/gpu/muscle` SHA-256 `aa51ef6d64449f96374ecd709878c275d196d23b1d76579c24899024ffd3eb40`.

Timing includes a new process, CUDA initialization (GPU runs), transfers, all CPU stages and output writing. `/usr/bin/time` columns are wall seconds, user seconds, system seconds and maximum RSS in KiB. No `-gpu_verify` or stage trace was enabled during timing. Tasks were serial; CPU8/GPU8 ensemble runs alternated by repetition. No separate warmup was performed. Inputs/page cache may be warm.

```bash
/usr/bin/time -f '%e %U %S %M' env OMP_NUM_THREADS=8 \
  build/gpu/muscle -align muscle/test_data/fa/BB11005 \
  -diversified -replicates 10 -output cpu.efa -backend cpu -threads 8 -quiet
# Repeat with -backend gpu; compare every output using cmp.
```

Single-alignment thread screening used `-perturb 1 -randseed 1`, each thread count three times. Median seconds: CPU1 2.77, CPU2 1.68, CPU4 1.22, CPU8 0.68. Eight threads were fastest among the tested choices; this is not proof of a global optimum or optimum for every family.

Ensemble CPU8: 7.43, 6.66, 7.66 seconds (median 7.43). GPU8: 5.01, 5.14, 4.79 (median 5.01). Ratio of medians: 1.483x. Three paired EFA outputs were byte-identical. Output SHA-256: `d3d9ce27bbcec73eb214f413f76cda55d8a6bbf9952aec5e6bf85776b8f85090`.

Small-family median times (three repetitions): BB11009 CPU2 0.06 s / GPU2 0.28 s; BB11002 CPU2 0.05 s / GPU2 0.21 s. CUDA overhead exceeds compute savings at this scale. Earlier one-shot CPU2/GPU2 ensemble observations of 21.38/11.10 seconds are superseded by the CPU8 comparison for the best tested CPU baseline.

Raw TSVs are in [benchmarks/](benchmarks/). They describe historical measurements preceding the new `muscle_gpu` entry point; validation of that entry point is a separate release check. No structural reference quality score or plant-family generalization is claimed.


### Super5 measurements from 2026-10-08

Performance executable `muscle_gpu` SHA-256 `222a547890e8cd01d010e4d2f957b504a24ba086e29efe4bdf55ceb529324b3e`; final help/CTest-only update SHA-256 `3aa4da64aca78a1b457db1cd7935b01ac2d129358b9cd791e1f88b296db112e4`. Posterior code is unchanged between them; timings belong to the performance identity.

Date 2026-10-08; same shared i9-14900K/A5000 server, conda GCC14.3/CUDA13.2, sm_86. Compilation used at most2 jobs; all runs were serial and used at most8 threads. CPU and CUDA selected by `-backend` in the same new `muscle_gpu` binary, controlling compiler/build differences. A subsequent one-shot CPU4 screen took34.35s on the same48-record four-permutation workload, with byte-identical output to CPU8; CPU8 was faster in this bounded comparison. CPU4 has only one measurement, not a three-run median. CPU8 is the chosen bounded baseline, not a proven Super5 global optimum. No timing run enabled verification or trace. `/usr/bin/time` includes process/CUDA startup, transfers, CPU pipeline and four output writes. No deliberate warmup; caches may be warm. Other server work was not suspended. GPU per-stage time and peak GPU memory were not sampled in these timing runs.

Input: first48 records of the supplied `muscle/test_data/rdrp/rdrp.fa` in its original order, without synthetic replication. This is a small real RdRp subset associated with the supplied MUSCLE test data, not a reconstruction of the paper's complete RdRp benchmark or a plant-family quality assessment. Input SHA-256 `618979738ce1052f9476748db759ae428c08470a804c151171a818aa738144df`.

```bash
python3 tools/make_rdrp_subset.py --count 48 --output rdrp_first48.fa
/usr/bin/time -f '%e %U %S %M' env OMP_NUM_THREADS=8 \
  build/gpu/muscle_gpu -super5 rdrp_first48.fa -threads 8 \
  -perturb 1 -randseed 1 -perm all -backend cpu -output 'cpu.@.afa'
# Repeat with -backend gpu and a different output pattern.
# Compare all four perm.seed files using cmp; seed=1.
```

| Backend | Run1 | Run2 | Run3 | Median | Range |
|---|---:|---:|---:|---:|---:|
| CPU8 |21.16 s|21.07 s|20.25 s|21.07 s|20.25–21.16 s|
| GPU8 |11.06 s|10.31 s|10.73 s|10.73 s|10.31–11.06 s|

Ratio of medians **1.964x**. Three alternating CPU/GPU pairs, each with4 output files, were byte-identical; CPU repetitions also share the same output hashes. Maximum host RSS in the measured runs: CPU209760–212396KiB, GPU289668–290356KiB. GPU peak memory was not measured; these RSS values are host process memory only. Raw public records: [super5_timings.json](benchmarks/super5_timings.json).

For the same48-record input with the default single tree permutation, separate3-run times were CPU8 12.78/12.07/13.32s, GPU8 5.47/5.55/5.49s; medians12.78/5.49s, **2.328x**. All three output pairs were byte-identical. These results describe a different output workload from `-perm all` and must not be mixed with it.

#### Retained failed equality case

The first60-record input SHA-256 is `a5b0738a87351909bafb76a8a56d9c1831a4795f816c4bf4f50c62749c02df1b`. Its first CPU8/GPU8 pair took17.64/8.58s but outputs differed, so the speed experiment stopped. No validated acceleration ratio is claimed for this case. Two additional CPU8 diagnostic runs also differed (EACluster membership and output hashes); UClust membership/path hashes agreed. GPU bitwise Post verification passed on all accelerated pairs, with58 cluster PPP commits and UClust/consensus/PProg stages present. See [Super5 limitations](SUPER5.md). The failure is retained in [super5_diagnosis.json](benchmarks/super5_diagnosis.json), including the failed timing pair.

This bounded implementation verification does not establish biological equivalence on all inputs, a repaired original race, structural-reference accuracy, or acceleration of every Super5 stage.

### Balifam protein alignment

The 2026-12-31 comparison used [Balifam100](https://github.com/rcedgar/balifam/tree/f2a46ac425834b4acecce7e0d7cd1439090ffca2/balifam100). Sort the 59 input files by byte size then name and take one-based ranks 1, 6, 11, …, 56. The 12 inputs contain 1,587 proteins, of which 387 have reference rows. We scored upper-case reference blocks with [QScore](https://github.com/rcedgar/qscore) and checked the counts independently. The means below give each family equal weight.

| Tool | Wall seconds, total | Max RSS, MiB | Max GPU, MiB | SP % | TC % |
|---|---:|---:|---:|---:|---:|
| Bioconda MUSCLE 5.3 | 340.56 | 557.6 | 0 | 90.60 | 67.92 |
| CUDA fork 0512711 | 329.65 | 4179.9 | 8396 | 90.60 | 67.92 |
| Compact CUDA | 54.41 | 530.7 | 332 | 90.60 | 67.92 |
| FAMSA 2.4.1 | 1.79 | 42.7 | 0 | 86.56 | 60.06 |

[Per-family measurements](benchmarks/balifam100.tsv) include exact residue-pair and column counts. The primary comparison is one timed invocation per tool and family. Separate validation and instrumented repeats were excluded. All 12 compact results matched the earlier CUDA fork byte for byte, with zero CPU fallbacks. Against Bioconda MUSCLE, PF00046 differed in row order and PF02223 differed at two alignment positions in each of four rows. The CPU backend at 0512711 also reproduced the PF02223 GPU result. All three MUSCLE variants had identical SP and TC per family.

Each timed process used the same eight efficiency cores on an i9-14900K with an RTX A5000 and CUDA 13.2. Commands used `-align INPUT -threads 8 -perturb 0 -randseed 1 -perm none -output OUTPUT`, with `-backend gpu` added for the two CUDA builds. FAMSA used `-t 7 INPUT OUTPUT` to leave a core for coordination. An independent BB11005 pilot showed severe oversubscription with eight FAMSA workers on eight pinned cores. Wall time includes process startup and I/O. RSS is GNU time's peak RSS. GPU memory is per-process NVML usage sampled about every 4 ms, including context overhead. CPU checks and compilation used separate cores on the same host. These timings describe this subset and hardware.

Super5 uses a separate path. On PF07679.1000 the original and experimental multi-threaded programs produced different alignments on repeat runs. Both reproduced the single-thread CPU output when limited to one thread. The Super5 scoring and clustering experiments are excluded from the compact path.

### CUDA sparse consistency

The 2027-01-01 test used the same 12 Balifam100 inputs, tools, core allocation, CPU host, scoring protocol and CLI parameters described above. The prior compact GPU build is commit `a2b8c84`. Measurements include process start, CUDA initialization, transfers, CPU stages and output. A timing pass runs each family once in a separate process. Timed invocations were serial, with neither tracing nor verification enabled. We ran three passes of the new build and three of FAMSA, with shuffled family order. Peak GPU memory is sampled per process and includes the CUDA context.

| Method | Total seconds per pass | Max RSS MiB | Max GPU MiB | Mean SP % | Mean TC % |
|---|---|---:|---:|---:|---:|
| Prior compact GPU | 54.41 | 530.7 | 332 | 90.60 | 67.92 |
| CUDA consistency | 14.77, 14.62, 14.42 | 531.3 | 1038 | 90.60 | 67.92 |
| FAMSA 2.4.1 | 2.12, 1.65, 2.09 | 46.8 | 0 | 86.56 | 60.06 |

[Family timings and reference scores](benchmarks/balifam_acceleration.tsv) list wall seconds per run and peak memory. Additional rows are equality checks only. To select these, remove the main 12 from the author's `balifam100/info/ids.txt` in file order, then take one-based ranks 1, 11, 21, 31 and 41. Every one of the 36 timed MUSCLE outputs matched the previous GPU alignment byte for byte with zero CPU pair fallbacks. A final rebuilt binary reproduced all 17 results. Tests cover this sample of families with 106–240 sequences. Super5 and large untested inputs are outside this claim.

#### Where the time went

A separate instrumented pass of the prior build took 54.54 s. Disjoint intervals included 25.59 s in CPU consistency, 11.01 s in refinement (10.27 s building profile posteriors), 5.11 s checking and storing pair results, 3.93 s returning pair data and synchronizing, 1.95 s in pair kernels and 1.86 s checking HMM snapshots. A separate CUDA consistency trace reduced consistency including graph transfers to 2.15 s and refinement to 2.72 s. Query-score payloads fell from 11.96 GB to 0.48 GB. These bytes cover the pair backend only. The sparse graph requires additional transfers and workspace.

Each retained coordinate is owned by a single thread. Sorted sparse row intersections preserve the order of the contributing sequences and residues. No new support threshold is applied during consistency. CPU profile workers split output rows, retaining the order of additions within each cell. The verification path compares GPU consistency to the CPU result. The one-MiB graph test exercises CPU fallback and compares it with CUDA. The previous CPU and GPU timings above remain a historical comparison.
