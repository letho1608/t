# examples/aot_native_accel.t — Hot AOT compilation to native machine code vs VM/JIT
import aot
import time

fn t_sum_squares(n: int) -> int:
    mut acc = 0
    mut i = 1
    while i <= n:
        acc = acc + (i * i) % 1000003
        i = i + 1
    return acc

fn main():
    let n = 2000000
    let aot_src = "fn native_sum_squares(n: int) -> int:\n    mut acc = 0\n    mut i = 1\n    while i <= n:\n        acc = acc + (i * i) % 1000003\n        i = i + 1\n    return acc\n"

    # Run in VM + JIT
    t0 = time.clock()
    let vm_res = t_sum_squares(n)
    let vm_ms = (time.clock() - t0) * 1000.0

    # Compile and execute via native AOT C99 backend
    with aot.compile_module(aot_src, "examples/_tmp_aot_demo") as mod:
        t1 = time.clock()
        let aot_res = mod.call_i64("native_sum_squares", "l", [n])
        let aot_ms = (time.clock() - t1) * 1000.0

        assert vm_res == aot_res, "VM/JIT and AOT results must match exactly"
        print(f"sum_squares({n}) = {aot_res}")
        print(f"  VM + JIT : {vm_ms:.2f} ms")
        print(f"  AOT C99  : {aot_ms:.2f} ms")

main()
