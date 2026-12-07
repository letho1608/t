# examples/signal_fft_tensor.t — Discrete Fourier Transform via native multi-dimensional tensors & @ matmul
import math
import time

fn main():
    let N = 64
    let pi2 = 2.0 * 3.141592653589793

    # Build a synthetic signal with frequencies k=3 (amp 1.0) and k=11 (amp 0.5)
    mut sig_row = []
    for n in range(N):
        let angle3 = pi2 * 3.0 * float(n) / float(N)
        let angle11 = pi2 * 11.0 * float(n) / float(N)
        sig_row.append(math.cos(angle3) + 0.5 * math.cos(angle11))
    let signal = tensor([sig_row])  # shape [1, N]

    # Build real (cos) and imaginary (-sin) DFT basis matrices [N, N/2]
    let bins = N // 2
    mut cos_rows = []
    mut sin_rows = []
    for n in range(N):
        mut cr = []
        mut sr = []
        for k in range(bins):
            let theta = pi2 * float(k) * float(n) / float(N)
            cr.append(math.cos(theta))
            sr.append(-math.sin(theta))
        cos_rows.append(cr)
        sin_rows.append(sr)

    let W_cos = tensor(cos_rows)
    let W_sin = tensor(sin_rows)

    t0 = time.clock()
    let re_part = signal @ W_cos
    let im_part = signal @ W_sin
    let dt_ms = (time.clock() - t0) * 1000.0

    # Extract top frequency peaks
    mut peaks = []
    for k in range(bins):
        let rv = re_part[0, k]
        let iv = im_part[0, k]
        let mag = math.sqrt(rv * rv + iv * iv) * 2.0 / float(N)
        if mag > 0.2:
            peaks.append([k, mag])

    print(f"Tensor DFT (N={N}, {bins} bins) computed in {dt_ms:.2f} ms")
    print("Detected dominant frequency peaks:")
    for p in peaks:
        print(f"  bin k={p[0]:>2} | amplitude = {p[1]:.4f}")

main()
