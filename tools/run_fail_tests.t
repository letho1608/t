# tools/run_fail_tests.t — Negative test runner verifying expected compile, runtime, and typecheck failures
import os
import path

trun = os.exepath()
root = os.getcwd()

fn parse_meta(src):
    mut mode = "run"
    mut expect = ""
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("# EXPECT-MODE:"):
            mode = s[14:].strip()
        elif s.startswith("# EXPECT-ERR:"):
            expect = s[13:].strip()
    return {"mode": mode, "expect": expect}

fn main():
    fail_dir = path.join(root, "tests", "fail")
    assert os.exists(fail_dir), "Missing tests/fail directory"
    entries = os.listdir(fail_dir)
    mut files = []
    for e in entries:
        if e.endswith(".t"):
            files.append(e)
    files.sort()

    mut passed = 0
    mut failed = 0
    for name in files:
        full = path.join(fail_dir, name)
        meta = parse_meta(os.read_file(full))
        mode = meta["mode"]
        expect = meta["expect"]

        mut cmd = [trun, full]
        if mode == "typecheck":
            cmd = [trun, path.join(root, "tools", "tcheck.t"), full]

        r = os.run(cmd)
        combined = (r["out"] + "\n" + r["err"]).lower()
        ok_rc = r["rc"] != 0
        ok_msg = (expect == "") or (expect.lower() in combined)

        if ok_rc and ok_msg:
            passed = passed + 1
        else:
            failed = failed + 1
            print("FAIL " + name + " (mode=" + mode + ", rc=" + str(r["rc"]) + ", expect='" + expect + "')")
            print("  output: " + (r["out"] + " " + r["err"]).strip())

    print("Negative tests: " + str(passed) + "/" + str(passed + failed) + " passed")
    if failed > 0:
        os.exit(1)
    print("FAIL-TESTS-ALL-GREEN")

main()
