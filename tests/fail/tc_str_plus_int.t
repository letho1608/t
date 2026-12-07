# EXPECT-MODE: typecheck
# EXPECT-ERR: TypeError
let a: str = "hello"
let b: int = 42
let c = a + b
print(c)
