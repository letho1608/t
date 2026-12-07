# tools/tprof.t — Execution & Compile-Time Profiler for T Programs
# Usage: trun tools/tprof.t [--runs 3] [--json] <script.t>
import os
import path
import time
import json

trun = os.exepath()

fn count_symbols(src):
    mut fns = 0
    mut structs = 0
    mut code_lines = 0
    for raw in src.splitlines():
        s = raw.strip()
        if s == "" or s.startswith("#"):
            continue
        code_lines = code_lines + 1
        if s.startswith("fn "):
            fns = fns + 1
        elif s.startswith("struct "):
            structs = structs + 1
    return {"code_lines": code_lines, "functions": fns, "structs": structs}

fn main():
    args = argv()
    if args.len == 0 or args[0] == "-h" or args[0] == "--help":
        print("Usage: trun tools/tprof.t [--runs N] [--json] <script.t>")
        return nil

    mut runs = 3
    mut as_json = false
    mut target = ""
    mut i = 0
    while i < args.len:
        if args[i] == "--runs" and i + 1 < args.len:
            runs = int(args[i + 1])
            i = i + 2
        elif args[i] == "--json":
            as_json = true
            i = i + 1
        else:
            target = args[i]
            i = i + 1

    if target == "" or not os.exists(target):
        os.stderr_write("tprof: file not found: " + target + "\n")
        os.exit(1)

    src = os.read_file(target)
    sym = count_symbols(src)
    tmp = os.mktemp("tprof")
    tb = path.join(tmp, "profiled.tb")

    # 1. Measure compile time
    tc0 = time.clock()
    rc = os.run([trun, "tcomp.tb", "-q", target, tb])
    compile_ms = (time.clock() - tc0) * 1000.0
    if rc["rc"] != 0:
        os.stderr_write("tprof: compile failed:\n" + rc["err"] + "\n")
        os.rmtree(tmp)
        os.exit(1)

    tb_bytes = os.read_file(tb).len

    # 2. Measure cold and warm executions
    mut times = []
    mut r_i = 0
    while r_i < runs:
        t0 = time.clock()
        rr = os.run([trun, tb])
        dt = (time.clock() - t0) * 1000.0
        if rr["rc"] != 0:
            os.stderr_write("tprof: runtime error:\n" + rr["err"] + "\n")
            os.rmtree(tmp)
            os.exit(1)
        times.append(dt)
        r_i = r_i + 1

    os.rmtree(tmp)

    mut best_ms = times[0]
    mut sum_ms = 0.0
    for v in times:
        if v < best_ms:
            best_ms = v
        sum_ms = sum_ms + v
    mean_ms = sum_ms / float(times.len)

    report = {
        "file": target,
        "code_lines": sym["code_lines"],
        "functions": sym["functions"],
        "structs": sym["structs"],
        "bytecode_bytes": tb_bytes,
        "compile_ms": compile_ms,
        "cold_run_ms": times[0],
        "best_run_ms": best_ms,
        "mean_run_ms": mean_ms,
        "runs": runs
    }

    if as_json:
        print(json.dumps(report, 2))
    else:
        print("=== tprof Report: " + target + " ===")
        print(f"  Source     : {sym['code_lines']} code lines, {sym['functions']} fn(s), {sym['structs']} struct(s)")
        print(f"  Bytecode   : {tb_bytes} bytes")
        print(f"  Compile    : {compile_ms:.2f} ms")
        print(f"  Cold Run   : {times[0]:.2f} ms")
        print(f"  Best Run   : {best_ms:.2f} ms (mean {mean_ms:.2f} ms over {runs} runs)")

main()
