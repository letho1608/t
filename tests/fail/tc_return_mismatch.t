# EXPECT-MODE: typecheck
# EXPECT-ERR: TypeError
fn bad_ret() -> int:
    return "not an int"
print(bad_ret())
