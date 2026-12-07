# EXPECT-MODE: typecheck
# EXPECT-ERR: TypeError
fn inc(x: int) -> int:
    return x + 1
print(inc("hello"))
