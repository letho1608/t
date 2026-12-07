# tools/test_new_tools.t — Automated verification for tlint, tdoc, tbench, tfuzz, tprof, and tpkg lock/verify
import os
import path
import json

trun = os.exepath()
root = os.getcwd()
tmp = os.mktemp("new_tools_test")

fn tool(name):
    return path.join(root, "tools", name)

fn run_expect(cmd, expect_rc, cwd_dir):
    r = os.run(cmd, "", cwd_dir)
    if r["rc"] != expect_rc:
        print("FAIL", cmd, "rc=" + str(r["rc"]), r["out"], r["err"])
        os.rmtree(tmp)
        os.exit(1)
    return r

# 1. tlint: clean file, dirty file (--check fails), --fix repairs, --json valid
clean_f = path.join(tmp, "clean.t")
dirty_f = path.join(tmp, "dirty.t")
os.write_file(clean_f, "# Clean sample\nfn add(a, b):\n    return a + b\nprint(add(1, 2))\n")
os.write_file(dirty_f, "fn bad():\n\treturn 1   \n")

r_clean = run_expect([trun, tool("tlint.t"), "--check", clean_f], 0, root)
assert "0 issue(s)" in r_clean["out"]

r_dirty = run_expect([trun, tool("tlint.t"), "--check", dirty_f], 1, root)
assert "W001" in r_dirty["out"] and "W002" in r_dirty["out"]

r_json = run_expect([trun, tool("tlint.t"), "--json", dirty_f], 0, root)
j_lint = json.loads(r_json["out"])
assert j_lint["warnings"] >= 2

run_expect([trun, tool("tlint.t"), "--fix", "--check", dirty_f], 0, root)
print("OK tlint")

# 2. tdoc: generate markdown doc for clean_f and verify docs/STDLIB.md exists
doc_out = path.join(tmp, "api.md")
r_doc = run_expect([trun, tool("tdoc.t"), "--out", doc_out, clean_f], 0, root)
assert os.exists(doc_out)
doc_txt = os.read_file(doc_out)
assert "fn add(a, b)" in doc_txt
assert os.exists(path.join(root, "docs", "STDLIB.md"))
print("OK tdoc")

# 3. tbench: save baseline and compare
base_json = path.join(tmp, "base.json")
r_b1 = run_expect([trun, tool("tbench.t"), "--runs", "2", "--warmup", "0", "--save", base_json, clean_f], 0, root)
assert os.exists(base_json)
r_b2 = run_expect([trun, tool("tbench.t"), "--runs", "2", "--warmup", "0", "--compare", base_json, clean_f], 0, root)
assert "%" in r_b2["out"]
print("OK tbench")

# 4. tfuzz: differential fuzzing VM+JIT vs Self-hosted Evaluator
r_fz = run_expect([trun, tool("tfuzz.t"), "--iters", "3", "--seed", "7"], 0, root)
assert "FUZZ-OK" in r_fz["out"]
print("OK tfuzz")

# 5. tprof: JSON profile output
r_pr = run_expect([trun, tool("tprof.t"), "--runs", "2", "--json", clean_f], 0, root)
j_pr = json.loads(r_pr["out"])
assert j_pr["functions"] == 1 and j_pr["bytecode_bytes"] > 0
print("OK tprof")

# 6. tpkg lock & verify + drift detection
pkg_dir = path.join(tmp, "mypkg")
os.mkdir(pkg_dir)
os.write_file(path.join(pkg_dir, "t.json"), "{\"name\": \"demo\", \"version\": \"0.1.0\"}\n")
os.write_file(path.join(pkg_dir, "main.t"), "print(123)\n")

run_expect([trun, tool("tpkg.t"), "lock"], 0, pkg_dir)
assert os.exists(path.join(pkg_dir, "tpkg.lock"))
r_ver = run_expect([trun, tool("tpkg.t"), "verify"], 0, pkg_dir)
assert "[OK]" in r_ver["out"]

# Mutate file -> verify MUST fail with drift
os.write_file(path.join(pkg_dir, "main.t"), "print(999)\n")
r_drift = run_expect([trun, tool("tpkg.t"), "verify"], 1, pkg_dir)
assert "drift" in r_drift["err"]
print("OK tpkg lock/verify")

os.rmtree(tmp)
print("NEW-TOOLS-ALL-GREEN")
