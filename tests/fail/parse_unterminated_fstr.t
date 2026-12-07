# EXPECT-MODE: run
# EXPECT-ERR: f-string
s = f"hello {1 + 2"
print(s)
