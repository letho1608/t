# EXPECT-MODE: typecheck
# EXPECT-ERR: TypeError
fn id(x: int) -> int:
    return x
let s: str = id(7)
print(s)
