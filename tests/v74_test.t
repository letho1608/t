# tests/v74_test.t — phân rã gán, except ... as e, builtin từ khoá dùng như giá trị
# (output khớp từng byte giữa VM và self/eval.t)

# --- phân rã gán ---
xs = [1, 2, 3, 4, 5]
a, b, c, d, e = xs
assert a == 1 and e == 5
first, *rest = xs
assert first == 1 and rest == [2, 3, 4, 5]
*init, last = xs
assert init == [1, 2, 3, 4] and last == 5
h, *mid, t = xs
assert h == 1 and mid == [2, 3, 4] and t == 5
p, *none, q = [1, 2]
assert p == 1 and none == [] and q == 2
x, y = 1, 2
x, y = y, x
assert x == 2 and y == 1
s1, s2 = "ab"
assert s1 == "a" and s2 == "b"
print(a, rest, init, mid, x, y)

fn stats(v):
    lo, hi = min(v), max(v)
    total, n = sum(v), len(v)
    return [lo, hi, total // n]
assert stats([4, 8, 6]) == [4, 8, 6]

mut pairs = []
for k, v in [["a", 1], ["b", 2]]:
    kk, vv = k, v * 10
    pairs.append(kk + str(vv))
assert pairs == ["a10", "b20"]
print(stats([1, 9, 2]), pairs)

# --- except ... as e ---
mut msgs = []
try:
    a, b = [1, 2, 3]
except as e1:
    msgs.append(e1)
try:
    a, *b, c = [1]
except as e2:
    msgs.append(e2)
try:
    raise "boom"
except "boom" as e3:
    msgs.append("named " + e3)
fn inner():
    try:
        raise "inner"
    except as ex:
        return "got " + ex
msgs.append(inner())
assert msgs == ["unpack: expected 2 values", "unpack: expected at least 2 values", "named boom", "got inner"]
print(msgs)

# --- builtin từ khoá dùng như giá trị ---
ws = ["ccc", "a", "bb"]
assert map(len, ws) == [3, 1, 2] and sorted(ws, len) == ["a", "bb", "ccc"]
assert max(ws, len) == "ccc" and min([5, -7, 3], abs) == 3
assert map(str, [1, 2]) == ["1", "2"] and map(int, ["3", "4"]) == [3, 4]
assert filter(abs, [0, 1, -2]) == [1, -2]
f = abs
assert f(-9) == 9
print(map(len, ws), sorted(ws, len))

# --- toán tử đầu dòng mở câu lệnh mới (không nối vào biểu thức dòng trên) ---
mut lb = 5
-3
assert lb == 5
mut lc = (1 +
    2)
lz = [1,
    2][
    0]
assert lc == 3 and lz == 1
print(lb, lc, lz)
print("V74 OK")
