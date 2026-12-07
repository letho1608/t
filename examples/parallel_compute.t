# examples/parallel_compute.t — Lock-free thread pool, unboxed VecI64 Radix Sort & Fibonacci IntMap
import thread
import vec
import fastmap
import time

fn main():
    # 1. Parallel Collatz across 4 native worker threads
    t0 = time.clock()
    total_steps = thread.par_collatz(200001, 4)
    dt_par = (time.clock() - t0) * 1000.0
    print(f"4-thread parallel Collatz(200k): {total_steps} steps in {dt_par:.2f} ms")

    # 2. Unboxed VecI64 8-pass O(N) LSD Radix Sort
    n = 200000
    with vec.i64_rand(n) as data:
        t1 = time.clock()
        data.radix_sort()
        dt_sort = (time.clock() - t1) * 1000.0
        mid_val = data[n // 2]
        assert data[0] <= mid_val <= data[n - 1]
        print(f"Unboxed VecI64 LSD Radix Sort ({n} items): {dt_sort:.2f} ms (min={data[0]}, max={data[n - 1]})")

        # 3. Zero-copy fused map-filter-sum pipeline
        t2 = time.clock()
        fused = data.fused_map_filter_sum(2, 1, 0)
        dt_fused = (time.clock() - t2) * 1000.0
        print(f"Fused map-filter-sum ({n} items): {fused} in {dt_fused:.2f} ms")

    # 4. Zero-boxing Fibonacci IntMap frequency counter
    with vec.i64_rand(200000) as v_keys:
        with fastmap.int_map(4096) as freq:
            t3 = time.clock()
            freq.batch_freq(v_keys, 1023)
            dt_map = (time.clock() - t3) * 1000.0
            print(f"Fibonacci IntMap 200k frequency count: {freq.len()} buckets in {dt_map:.2f} ms (sum={freq.sum_vals()})")

main()
