# tests/methods.t — method mở rộng v7.2 của str / list / dict
# (ngữ nghĩa khớp Python; output khớp từng byte giữa VM và self/eval.t)

# --- str ---
s = "  banana band  "
assert s.lstrip() == "banana band  "
assert s.rstrip() == "  banana band"
assert "\t\n x".lstrip() == "x"
assert "banana".count("an") == 2
assert "aaaa".count("aa") == 2
assert "abc".count("") == 4
assert "abc".count("z") == 0
assert "banana".rfind("an") == 3
assert "banana".rfind("x") == -1
assert "ab".rfind("abc") == -1
assert "abc".rfind("") == 3
assert "123".isdigit() and not "12a".isdigit() and not "".isdigit()
assert "abC".isalpha() and not "ab1".isalpha()
assert "a1B2".isalnum() and not "a 1".isalnum()
assert " \t\r\n".isspace() and not "a ".isspace() and not "".isspace()
print(s.lstrip(), "|", s.rstrip(), "|", "banana".count("a"), "banana".rfind("a"))

# --- list ---
mut xs = [3, 1, 2, 1]
xs.remove(1)
assert xs == [3, 2, 1]
assert xs.count(1) == 1 and xs.count(9) == 0
xs.reverse()
assert xs == [1, 2, 3]
mut empty = []
empty.reverse()
assert empty == []
ys = xs.copy()
ys.append(99)
assert xs == [1, 2, 3] and ys == [1, 2, 3, 99]
mut zs = [5, 3, 9, 1]
assert zs.sort() == nil
assert zs == [1, 3, 5, 9]
mut ws = ["ccc", "a", "bb"]
ws.sort(fn(x): x.len)
assert ws == ["a", "bb", "ccc"]
mut caught = ""
try:
    xs.remove(42)
except:
    caught = err
assert "not found" in caught
print(xs, ys, zs, ws)

# --- dict ---
mut d = {"a": 1, "b": 2}
assert d.pop("a") == 1
assert d == {"b": 2}
assert d.pop("zz", -1) == -1
d.update({"b": 20, "c": 3})
assert d == {"b": 20, "c": 3}
d.update(d)
assert d.keys() == ["b", "c"]
e2 = d.copy()
e2["q"] = 1
assert d == {"b": 20, "c": 3} and e2.len == 3
caught = ""
try:
    d.pop("nope")
except:
    caught = err
assert "missing" in caught
print(d, e2)

# --- vòng nóng (JIT/OSR thoái về interpreter cho method lạ phải đúng) ---
mut acc = 0
for i in range(20000):
    t = [i, i + 1]
    t.reverse()
    acc = acc + t.count(i) + t.copy()[0]
assert acc == 200030000
print(acc)
print("METHODS OK")
