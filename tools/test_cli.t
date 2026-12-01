# test_cli.t — Kiểm thử dòng lệnh các công cụ tcheck / ffmt / taot / trun --version
# Khoá lỗi: các tool từng bỏ đối số đầu tiên khi nó kết thúc bằng ".t"
# (argv() không chứa tên script), khiến `tcheck a.t` chỉ in hướng dẫn.
import os
import path

trun = os.exepath()
root = os.getcwd()
tmp = os.mktemp("cli_test")

fn tool(name):
    return path.join(root, "tools", name)

fn run_ok(args_list, expect_rc):
    r = os.run(args_list, "", tmp)
    if r["rc"] != expect_rc:
        print("FAIL", args_list, "rc=" + str(r["rc"]), r["out"], r["err"])
        os.exit(1)
    return r

good = path.join(tmp, "good.t")
bad = path.join(tmp, "bad.t")
messy = path.join(tmp, "messy.t")
os.write_file(good, "fn add(a: int, b: int) -> int:\n    return a + b\nprint(add(2, 3))\n")
os.write_file(bad, "fn f(a: int) -> int:\n    return a\nlet s: str = f(1)\n")
os.write_file(messy, "fn g(x):\n  return x + 1\nprint(g(1))\n")

# 1. trun --version khớp phiên bản hiện tại
rv = run_ok([trun, "--version"], 0)
assert rv["out"].startswith("T 7.4 ")
print("OK version")

# 2. tcheck: file đầu tiên phải được kiểm tra, không bị nuốt mất
r1 = run_ok([trun, tool("tcheck.t"), good], 0)
assert "[OK]" in r1["out"] and "good.t" in r1["out"]
r2 = run_ok([trun, tool("tcheck.t"), bad], 1)
assert "TypeError" in r2["err"]
r3 = run_ok([trun, tool("tcheck.t"), good, good], 0)
assert r3["out"].count("[OK]") == 2
print("OK tcheck")

# 3. ffmt: --check báo đúng file, format tại chỗ rồi idempotent
r4 = run_ok([trun, tool("ffmt.t"), "--check", good], 0)
assert "ok " in r4["out"]
r5 = os.run([trun, tool("ffmt.t"), "--check", messy], "", tmp)
assert r5["rc"] != 0 and "needs-fmt" in r5["out"]
run_ok([trun, tool("ffmt.t"), messy], 0)
assert "    return x + 1" in os.read_file(messy)
r6 = run_ok([trun, tool("ffmt.t"), "--check", messy], 0)
assert "ok " in r6["out"]
r7 = run_ok([trun, messy], 0)
assert r7["out"].strip() == "2"
print("OK ffmt")

# 4. taot: phát C / Rust từ file đầu vào
rc_ = run_ok([trun, tool("taot.t"), "--emit-c", good], 0)
assert "long long add(long long a, long long b)" in rc_["out"]
rr = run_ok([trun, tool("taot.t"), "--emit-rs", good], 0)
assert "pub extern \"C\" fn add" in rr["out"]
out_c = path.join(tmp, "good.c")
run_ok([trun, tool("taot.t"), "--emit-c", good, out_c], 0)
assert os.exists(out_c)
print("OK taot")

os.rmtree(tmp)
print("CLI-ALL-GREEN")
