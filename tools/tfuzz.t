# tools/tfuzz.t — Differential Fuzzer (VM+JIT vs Self-Hosted Evaluator)
# Generates random valid T programs and verifies byte-for-byte output equivalence.
# Usage: trun tools/tfuzz.t [--iters 20] [--seed 42]
import os
import path

trun = os.exepath()

mut RNG = 1234567

fn next_rand():
    RNG = (RNG * 1103515245 + 12345) & 2147483647
    return RNG

fn rand_int(lo, hi):
    return lo + (next_rand() % (hi - lo + 1))

fn gen_expr(depth):
    if depth <= 0:
        r = rand_int(0, 3)
        if r == 0:
            return str(rand_int(-25, 25))
        if r == 1:
            return "x"
        if r == 2:
            return "y"
        return str(rand_int(1, 9))

    op_idx = rand_int(0, 5)
    a = gen_expr(depth - 1)
    b = gen_expr(depth - 1)
    if op_idx == 0:
        return "(" + a + " + " + b + ")"
    if op_idx == 1:
        return "(" + a + " - " + b + ")"
    if op_idx == 2:
        return "(" + a + " * " + str(rand_int(-5, 5)) + ")"
    if op_idx == 3:
        d = rand_int(1, 7)
        if rand_int(0, 1) == 0:
            return "(" + a + " // " + str(d) + ")"
        return "(" + a + " // -" + str(d) + ")"
    if op_idx == 4:
        d = rand_int(1, 7)
        return "(" + a + " % " + str(d) + ")"
    return "(" + a + " if (" + b + " > 0) else " + str(rand_int(-10, 10)) + ")"

fn gen_program(idx):
    x0 = rand_int(-15, 15)
    y0 = rand_int(-15, 15)
    n_loop = rand_int(3, 12)
    e1 = gen_expr(2)
    e2 = gen_expr(2)
    c_lo = rand_int(-10, 0)
    c_hi = rand_int(1, 15)

    mut lines = []
    lines.append("fn step(x, y):")
    lines.append("    a = " + e1)
    lines.append("    b = " + e2)
    lines.append("    if " + str(c_lo) + " <= a < " + str(c_hi) + ":")
    lines.append("        return a + b")
    lines.append("    return a - b")
    lines.append("")
    lines.append("mut acc = 0")
    lines.append("mut xs = []")
    lines.append("for i in range(" + str(n_loop) + "):")
    lines.append("    v = step(" + str(x0) + " + i, " + str(y0) + " - i)")
    lines.append("    acc = acc + v")
    lines.append("    xs.append(v)")
    lines.append("first, *mid, last = xs")
    lines.append("print(acc, first, last, mid.len, xs[-1])")
    return "\n".join(lines) + "\n"

fn main():
    args = argv()
    mut iters = 20
    mut seed = 42
    mut i = 0
    while i < args.len:
        if args[i] == "--iters" and i + 1 < args.len:
            iters = int(args[i + 1])
            i = i + 2
        elif args[i] == "--seed" and i + 1 < args.len:
            seed = int(args[i + 1])
            i = i + 2
        elif args[i] == "-h" or args[i] == "--help":
            print("Usage: trun tools/tfuzz.t [--iters N] [--seed S]")
            return nil
        else:
            i = i + 1

    RNG = seed
    tmp = os.mktemp("tfuzz")
    mut passed = 0
    mut k = 0
    while k < iters:
        src = gen_program(k)
        fpath = path.join(tmp, "fuzz_" + str(k) + ".t")
        os.write_file(fpath, src)

        # 1. Run on VM + JIT
        rv = os.run([trun, fpath])
        if rv["rc"] != 0:
            print("FUZZ VM FAIL at iter " + str(k) + " (seed=" + str(seed) + "):")
            print(src)
            print(rv["err"])
            os.rmtree(tmp)
            os.exit(1)
        vm_out = rv["out"].strip()

        # 2. Run on Self-hosted Evaluator in isolated child process
        ev_runner = path.join(tmp, "ev_run.t")
        os.write_file(ev_runner, "import eval\nimport os\neval.run_src(os.read_file(\"" + fpath.replace("\\", "\\\\") + "\"))\n")
        re_ = os.run([trun, ev_runner])
        if re_["rc"] != 0:
            print("FUZZ EVAL FAIL at iter " + str(k) + " (seed=" + str(seed) + "):")
            print(src)
            print(re_["err"])
            os.rmtree(tmp)
            os.exit(1)
        ev_out = re_["out"].strip()

        if vm_out != ev_out:
            print("FUZZ DIVERGENCE at iter " + str(k) + " (seed=" + str(seed) + "):")
            print(src)
            print("  VM+JIT   :", vm_out)
            print("  Evaluator:", ev_out)
            os.rmtree(tmp)
            os.exit(1)

        passed = passed + 1
        k = k + 1

    os.rmtree(tmp)
    print("tfuzz: " + str(passed) + "/" + str(iters) + " differential tests matched (seed=" + str(seed) + ") -> FUZZ-OK")

main()
