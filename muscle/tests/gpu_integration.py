#!/usr/bin/env python3
"""T06 GPU integration check.

Runs the real binary with -backend gpu under several configurations and compares
every result with the CPU reference through compare_alignments.py:
  * plain gpu
  * gpu + -gpu_verify (per-pair CPU oracle, failing pairs fall back)
  * gpu + -gpu_mem_mb 1 (a separate long pair forces fallback)
  * gpu + -stage_trace FILE (JSONL must be valid and must not touch the MSA)

Exit codes: 0 = all configurations match, 1 = mismatch, 77 = skipped (no GPU).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, log_path):
    with open(log_path, "wb") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode


def gpu_available(muscle):
    # `-backend gpu -h` cannot tell us; probe by running a tiny alignment and
    # inspecting the exit code plus the message.
    proc = subprocess.run([muscle, "-align", os.devnull, "-output", os.devnull,
                           "-backend", "gpu"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = proc.stdout.decode(errors="replace")
    if "CUDA" in text and ("not compiled in" in text or "no CUDA device" in text
                           or "no usable CUDA runtime" in text):
        return False, text.strip().splitlines()[-1] if text.strip() else "no CUDA"
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--muscle", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--reference", required=True, help="CPU reference alignment")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed-args", default="-perturb 1 -randseed 1")
    ap.add_argument("--skip-probe", action="store_true")
    args = ap.parse_args()

    if not args.skip_probe:
        ok, why = gpu_available(args.muscle)
        if not ok:
            print("SKIP: %s" % why)
            return 77

    os.makedirs(args.workdir, exist_ok=True)
    configs = [
        ("gpu", []),
        ("gpu_verify", ["-gpu_verify"]),
        ("gpu_mem1", ["-gpu_mem_mb", "1"]),
        ("gpu_trace", ["-stage_trace", os.path.join(args.workdir, "trace.jsonl")]),
    ]

    failures = 0
    for name, extra in configs:
        out = os.path.join(args.workdir, "%s.afa" % name)
        log = os.path.join(args.workdir, "%s.log" % name)
        cmd = [args.muscle, "-align", args.input, "-output", out,
               "-threads", str(args.threads), "-backend", "gpu"]
        cmd += args.seed_args.split()
        cmd += extra
        rc = run(cmd, log)
        if rc != 0:
            print("FAIL %s: exit %d (see %s)" % (name, rc, log))
            failures += 1
            continue

        cmp_cmd = [sys.executable, os.path.join(HERE, "compare_alignments.py"),
                   "--input", args.input, "--reference", args.reference,
                   "--candidate", out, "--require", "bytes"]
        cmp_proc = subprocess.run(cmp_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print("config %-12s exit=%d compare_exit=%d" % (name, rc, cmp_proc.returncode))
        if cmp_proc.returncode != 0:
            print(cmp_proc.stdout.decode(errors="replace"))
            failures += 1

    trace = os.path.join(args.workdir, "trace.jsonl")
    if not os.path.exists(trace):
        print("FAIL: -stage_trace produced no file (the trace check cannot be skipped)")
        failures += 1
    else:
        n = 0
        bad = 0
        cuda_records = 0
        with open(trace) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                n += 1
                try:
                    rec = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                required = ("schema", "run_id", "family_id", "replicate_id",
                            "pair_index", "stage", "thread_id", "wall_ns",
                            "cpu_work_ns", "device_ms", "cells", "nnz", "bytes",
                            "backend", "fallback_reason")
                if rec.get("schema") != 1 or any(k not in rec for k in required):
                    bad += 1
                if rec.get("backend") == "cuda-pair-v1":
                    cuda_records += 1
        print("stage_trace: lines=%d invalid=%d cuda_backend_records=%d"
              % (n, bad, cuda_records))
        if bad or n == 0:
            failures += 1
        if cuda_records == 0:
            print("FAIL: the trace contains no record produced by the cuda-pair-v1 "
                  "backend (structured check, independent of the log text search)")
            failures += 1

    # A silent whole-run CPU fallback reproduces the CPU reference byte for byte,
    # so correctness of the output is not evidence that the GPU ran.  Require the
    # CUDA backend to appear in a log or trace.
    gpu_evidence = False
    for name, _ in configs:
        log = os.path.join(args.workdir, "%s.log" % name)
        if os.path.exists(log):
            with open(log, errors="replace") as f:
                if "cuda-pair-v1" in f.read():
                    gpu_evidence = True
        trace = os.path.join(args.workdir, "trace.jsonl")
        if os.path.exists(trace):
            with open(trace, errors="replace") as f:
                if "cuda-pair-v1" in f.read():
                    gpu_evidence = True
    if not gpu_evidence:
        print("FAIL: no evidence that the cuda-pair-v1 backend actually ran "
              "(output correctness alone cannot prove a GPU was used)")
        failures += 1

    # 18 distinct proteins give 153 jobs, covering the 128-job boundary,
    # both sequence orientations, multiple length bins and consistency.
    # Compare to the unchanged CPU path with the same HMM and random seed.
    multibatch = os.path.join(args.workdir, "multibatch.fa")
    residues = "ACDEFGHIKLMNPQRSTVWY"
    with open(multibatch, "w") as handle:
        for k, change in enumerate(residues[:18]):
            seq = residues[:9] + change + residues[10:] + residues[:(k * 7) % 19]
            handle.write(">seq%d\n%s\n" % (k, seq))
    outputs = []
    for backend in ("cpu", "gpu"):
        out = os.path.join(args.workdir, "multibatch_" + backend + ".afa")
        log = os.path.join(args.workdir, "multibatch_" + backend + ".log")
        cmd = [args.muscle, "-align", multibatch, "-output", out, "-backend", backend,
               "-threads", "2", "-perturb", "1", "-randseed", "1"]
        if backend == "gpu":
            cmd.append("-gpu_verify")
        if run(cmd, log):
            print("FAIL: multibatch", backend)
            return 1
        outputs.append(out)
    with open(log) as handle:
        report = handle.read()
        if ("pairs=153 ok=153 cpu_fallback=0" not in report or
                "verify_checked=153 verify_failed=0" not in report or
                "batches=1 " in report):
            print("FAIL: expected multiple verified CUDA batches")
            failures += 1
    with open(outputs[0], "rb") as a, open(outputs[1], "rb") as b:
        if a.read() != b.read():
            print("FAIL: multibatch output differs from CPU")
            failures += 1

    # Keep the logarithmic cutoff and final support distinct. Test the
    # compact transfer without verify and the dense cross-check with verify.
    for iters in (0, 1, 3):
        files = []
        for backend in ("cpu", "gpu"):
            stem = os.path.join(args.workdir, "rounds_%d_%s" % (iters, backend))
            cmd = [args.muscle, "-align", multibatch, "-output", stem + ".afa",
                   "-backend", backend, "-threads", "2", "-consiters", str(iters),
                   "-refineiters", "3", "-randseed", "1"]
            if backend == "gpu" and iters == 1:
                cmd.append("-gpu_verify")
            if run(cmd, stem + ".log"):
                print("FAIL: consistency rounds", iters, backend)
                return 1
            files.append(stem + ".afa")
        with open(stem + ".log") as handle:
            if ("CUDA consistency:" in handle.read()) != (iters > 0):
                print("FAIL: unexpected consistency dispatch", iters)
                failures += 1
        with open(files[0], "rb") as a, open(files[1], "rb") as b:
            if a.read() != b.read():
                print("FAIL: consistency output differs", iters)
                failures += 1

    # Exercise both sides of the single-warp, two-warp and shared-memory
    # cutoffs. Keep each width in its own launch, in both orientations.
    for width in (31, 32, 63, 64, 255, 256):
        stem = os.path.join(args.workdir, "rolling_%d" % width)
        seq = (residues * 16)[:width]
        with open(stem + ".fa", "w") as handle:
            handle.write(">a\n%s\n>b\n%s\n>c\n%s\n" %
                         (seq, seq + "GAK", seq[1:] + "W"))
        for backend in ("cpu", "gpu"):
            cmd = [args.muscle, "-align", stem + ".fa", "-output", stem + backend + ".afa",
                   "-backend", backend, "-threads", "2", "-refineiters", "5"]
            if backend == "gpu":
                cmd.append("-gpu_verify")
            if run(cmd, stem + backend + ".log"):
                print("FAIL: rolling-state width", width, backend)
                return 1
        with open(stem + "gpu.log") as handle:
            report = handle.read()
        if "verify_checked=3 verify_failed=0" not in report or "cpu_fallback=0" not in report:
            print("FAIL: missing verified CUDA pairs at width", width)
            failures += 1
        with open(stem + "cpu.afa", "rb") as a, open(stem + "gpu.afa", "rb") as b:
            if a.read() != b.read():
                print("FAIL: rolling-state output at width", width)
                failures += 1

    # Each pair fits in 1 MiB. Their combined graph exceeds it.
    bounded = os.path.join(args.workdir, "bounded.fa")
    with open(bounded, "w") as handle:
        for k in range(40):
            seq = residues * 4 + residues[k // 20] + residues[k % 20]
            handle.write(">sample%d\n%s\n" % (k, seq))
    for mb in (1, 64):
        stem = os.path.join(args.workdir, "graph_%d" % mb)
        cmd = [args.muscle, "-align", bounded, "-output", stem + ".afa",
               "-backend", "gpu", "-threads", "2", "-refineiters", "3",
               "-gpu_mem_mb", str(mb)]
        if run(cmd, stem + ".log"):
            print("FAIL: bounded consistency", mb)
            return 1
        with open(stem + ".log") as handle:
            log = handle.read()
        expected = "CPU consistency:" if mb == 1 else "CUDA consistency:"
        if expected not in log or "pairs=780 ok=780 cpu_fallback=0" not in log:
            print("FAIL: unexpected resource fallback", mb)
            failures += 1
        with open(stem + ".afa", "rb") as handle:
            if mb == 1:
                bounded_ref = handle.read()
            elif bounded_ref != handle.read():
                print("FAIL: CPU fallback and CUDA consistency differ")
                failures += 1

    # A small pair fits in one MiB. The longer one exceeds that budget
    # even with three rolling diagonals. Require an actual, exact fallback.
    long_input = os.path.join(args.workdir, "budget.fa")
    with open(long_input, "w") as handle:
        handle.write(">a\n" + "MKTLA" * 108 + "\n>b\n" + "MKTLV" * 108 + "\n")
    paths = []
    for backend in ("cpu", "gpu"):
        out = os.path.join(args.workdir, "budget_" + backend + ".afa")
        log = os.path.join(args.workdir, "budget_" + backend + ".log")
        cmd = [args.muscle, "-align", long_input, "-output", out, "-backend", backend,
               "-threads", "2", "-gpu_mem_mb", "1"]
        if run(cmd, log) != 0:
            print("FAIL: budget regression", backend)
            return 1
        paths.append(out)
    with open(log) as handle:
        if "cpu_fallback=1" not in handle.read():
            print("FAIL: one-MiB budget was ignored")
            failures += 1
    with open(paths[0], "rb") as a, open(paths[1], "rb") as b:
        if a.read() != b.read():
            print("FAIL: resource fallback changed alignment bytes")
            failures += 1

    if failures:
        print("gpu_integration: FAILED (%d)" % failures)
        return 1
    print("GPU_INTEGRATION_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
