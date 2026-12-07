# tools/tbench.t — Statistical Micro-Benchmark Runner with Baseline Regression Detection
# Usage: trun tools/tbench.t [--runs 5] [--warmup 1] [--save base.json] [--compare base.json] <script.t> [...]
import os
import path
import time
import json

trun = os.exepath()

fn stats(samples):
    mut xs = samples.copy()
    xs.sort()
    n = xs.len
    mut total = 0.0
    for v in xs:
        total = total + v
    mean = total / float(n)
    med = xs[n // 2]
    p95_idx = int(float(n - 1) * 0.95)
    return {
        "min_ms": xs[0],
        "median_ms": med,
        "mean_ms": mean,
        "p95_ms": xs[p95_idx],
        "max_ms": xs[n - 1]
    }

fn bench_script(src_path, warmup, runs, tmp_dir):
    tb = path.join(tmp_dir, path.basename(src_path) + ".tb")
    rc = os.run([trun, "tcomp.tb", "-q", src_path, tb])
    assert rc["rc"] == 0, "compile failed for " + src_path + ": " + rc["err"]

    mut w = 0
    while w < warmup:
        rw = os.run([trun, tb])
        assert rw["rc"] == 0, "warmup failed for " + src_path + ": " + rw["err"]
        w = w + 1

    mut samples = []
    mut i = 0
    while i < runs:
        t0 = time.clock()
        r = os.run([trun, tb])
        dt_ms = (time.clock() - t0) * 1000.0
        assert r["rc"] == 0, "run failed for " + src_path + ": " + r["err"]
        samples.append(dt_ms)
        i = i + 1

    return stats(samples)

fn main():
    args = argv()
    if args.len == 0 or args[0] == "-h" or args[0] == "--help":
        print("Usage: trun tools/tbench.t [--runs N] [--warmup W] [--save file.json] [--compare file.json] <file.t> [...]")
        return nil

    mut runs = 5
    mut warmup = 1
    mut save_path = ""
    mut cmp_path = ""
    mut scripts = []
    mut i = 0
    while i < args.len:
        a = args[i]
        if a == "--runs" and i + 1 < args.len:
            runs = int(args[i + 1])
            i = i + 2
        elif a == "--warmup" and i + 1 < args.len:
            warmup = int(args[i + 1])
            i = i + 2
        elif a == "--save" and i + 1 < args.len:
            save_path = args[i + 1]
            i = i + 2
        elif a == "--compare" and i + 1 < args.len:
            cmp_path = args[i + 1]
            i = i + 2
        else:
            scripts.append(a)
            i = i + 1

    mut baseline = nil
    if cmp_path != "" and os.exists(cmp_path):
        baseline = json.loads(os.read_file(cmp_path))

    tmp_dir = os.mktemp("tbench_stat")
    mut results = {}

    print(f"{'Benchmark':<28} | {'Min (ms)':>9} | {'Med (ms)':>9} | {'Mean (ms)':>9} | {'P95 (ms)':>9} | Delta")
    print("-----------------------------------------------------------------------------------------")

    for sp in scripts:
        st = bench_script(sp, warmup, runs, tmp_dir)
        name = path.basename(sp)
        results[name] = st
        mut delta = "-"
        if baseline != nil and baseline.has(name):
            old_med = baseline[name]["median_ms"]
            if old_med > 0.0:
                pct = ((st["median_ms"] - old_med) / old_med) * 100.0
                sign = "+" if pct >= 0.0 else ""
                delta = f"{sign}{pct:.1f}%"
        print(f"{name:<28} | {st['min_ms']:>9.2f} | {st['median_ms']:>9.2f} | {st['mean_ms']:>9.2f} | {st['p95_ms']:>9.2f} | {delta}")

    os.rmtree(tmp_dir)

    if save_path != "":
        os.write_file(save_path, json.dumps(results, 2) + "\n")
        print("Saved baseline to " + save_path)

main()
