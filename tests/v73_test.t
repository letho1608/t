# tests/v73_test.t — tính năng ngôn ngữ v7.3
# (output khớp từng byte giữa VM và self/eval.t; semantics theo Python trừ round nửa-ra-xa-0)

# --- toán tử // và //= (floor như Python) ---
assert 7 // 2 == 3 and -7 // 2 == -4 and 7 // -2 == -4 and -7 // -2 == 3
assert 7.5 // 2 == 3.0 and -7.5 // 2 == -4.0
mut q = 17
q //= 5
assert q == 3
mut caught = ""
try:
    print(1 // 0)
except:
    caught = err
assert "division by zero" in caught
print(7 // 2, -7 // 2, 7.5 // 2, q)

# --- so sánh nối chuỗi ---
x = 7
assert 1 < 2 < 3 and not (3 > 2 > 2) and 1 <= x <= 10 and 0 < x - 1 < 7
assert 1 < x < 10 < 20
print(1 < 2 < 3, 3 > 2 > 2, 0 < x - 1 < 6)

# --- chỉ số âm ---
xs = [10, 20, 30]
s = "hello"
assert xs[-1] == 30 and xs[-3] == 10 and s[-1] == "o" and s[-5] == "h"
xs[-1] = 99
assert xs == [10, 20, 99]
t = tensor([[1, 2], [3, 4]])
assert t[-1, -1] == 4 and t[-1][0] == 3
caught = ""
try:
    print(xs[-4])
except:
    caught = err
assert "out of range" in caught
print(xs[-1], s[-2], t[-1, -2])

# --- lặp chuỗi ---
assert "ab" * 3 == "ababab" and 3 * "-" == "---" and "x" * 0 == "" and "x" * -2 == ""
print("ab" * 3, [0] * 3)

# --- range có bước ---
assert range(0, 10, 3) == [0, 3, 6, 9] and range(10, 0, -3) == [10, 7, 4, 1]
assert range(5, 5, 1) == [] and range(0, -5, -1) == [0, -1, -2, -3, -4]
mut acc = 0
for i in range(10, 0, -2):
    acc = acc + i
assert acc == 30
print(range(1, 20, 6))

# --- builtin mới ---
assert list("abc") == ["a", "b", "c"] and list() == [] and list({"a": 1, "b": 2}) == ["a", "b"]
ys = [3, 1, 2]
assert sorted(ys) == [1, 2, 3] and ys == [3, 1, 2]
assert sorted(["ccc", "a", "bb"], fn(w): w.len) == ["a", "bb", "ccc"]
assert divmod(7, 2) == [3, 1] and divmod(-7, 2) == [-4, 1]
assert pow(2, 10) == 1024 and pow(3, 4, 5) == 1 and pow(-3, 3, 7) == 1 and pow(5, 2, -3) == -2
assert pow(2, 100, 1000000007) == 976371285
assert hex(255) == "0xff" and hex(-255) == "-0xff" and bin(5) == "0b101" and oct(8) == "0o10"
assert int("ff", 16) == 255 and int("0x1F", 0) == 31 and int("-101", 2) == -5 and int(" 42 ", 10) == 42
assert int("1_000", 10) == 1000 and int("z", 36) == 35
assert round(2.567, 2) == 2.57 and round(1234, -2) == 1200 and round(7, 2) == 7
assert min(3, 1, 2) == 1 and max(3, 1, 2) == 3
assert max(["a", "ccc", "bb"], fn(w): w.len) == "ccc" and min([5, -7, 3], fn(v): v * v) == 3
assert any([]) == false and all([]) == true
print(sorted("cba"), divmod(7.5, 2), hex(4096), int("777", 8), round(-2.567, 1))

# --- format() và f-string {x:spec} ---
assert format(3.14159, ".3f") == "3.142" and format(42, "08b") == "00101010"
assert format("x", "*>4") == "***x" and format(1.5) == "1.5" and format(7, "+") == "+7"
assert format(1234567, ",") == "1,234,567" and format(1234.5678, ",.2f") == "1,234.57"
assert format(-42, "05") == "-0042" and format(255, "#x") == "0xff" and format(255, "X") == "FF"
assert format(0.25, ".1%") == "25.0%" and format(1e10, "e") == "1.000000e+10"
assert format("ab", "^6") == "  ab  " and format(42, "<5") == "42   "
v = 3.14159
assert f"{v:.2f}|{42:>5}|{'ab':^6}|{x}" == "3.14|   42|  ab  |7"
assert f"{xs[0:1]}|{ {'k': 1}['k'] }" == "[10]|1"
print(f"{v:8.3f}|{255:#010x}|{-3.5:+.1f}|{x:03}")

# --- method str / dict mới ---
assert "42".zfill(5) == "00042" and "-42".zfill(5) == "-0042"
assert "ab".ljust(4) == "ab  " and "ab".rjust(4, ".") == "..ab" and "ab".center(5, "*") == "**ab*"
assert "x".center(4) == " x  " and "toolong".center(3) == "toolong"
assert "hello wORLD 3x".title() == "Hello World 3X" and "hELLO".capitalize() == "Hello"
assert "a\nb\r\nc\rd\n".splitlines() == ["a", "b", "c", "d"] and "".splitlines() == []
assert "banana".index("n") == 2
assert "k=v=w".partition("=") == ["k", "=", "v=w"] and "kv".partition("=") == ["kv", "", ""]
assert "a,b,c,d".split(",", 2) == ["a", "b", "c,d"] and "a,b".split(",", 0) == ["a,b"]
d = {"a": 1}
assert d.setdefault("a", 5) == 1 and d.setdefault("b", 7) == 7 and d.setdefault("c") == nil
assert d == {"a": 1, "b": 7, "c": nil}
print("a,b,c".split(",", 1), "ab".center(6, "-"), d)

# --- vòng nóng: JIT/OSR thoái về interpreter khi gặp chỉ số âm / // / chuỗi nối ---
fn hot(n):
    zs = [1, 2, 3, 4, 5]
    mut a = 0
    mut c = 0
    for i in range(n):
        a = a + zs[-1 - i % 5] + i // 3 - (0 - i) // 7
        if 10 < i % 50 < 40:
            c = c + 1
        zs[-1] = i % 9
    return [a, c, zs]
r = hot(30000)
assert r == [214365426, 17400, [1, 2, 3, 4, 2]]
print(r)
print("V73 OK")
