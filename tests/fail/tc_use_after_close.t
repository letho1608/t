# EXPECT-MODE: typecheck
# EXPECT-ERR: BorrowError
let h = open("dummy.txt")
h.close()
print(h)
