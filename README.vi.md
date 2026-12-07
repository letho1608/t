<div align="center">

# Ngôn ngữ Lập trình T

**Ngôn ngữ lập trình tự chủ (self-hosted) tích hợp sẵn tensor đa chiều, trình biên dịch JIT kép cho x86-64 và ARM64, cùng bộ tính đạo hàm tự động (autograd).**

[![CI](https://github.com/letho1608/t/actions/workflows/ci.yml/badge.svg)](https://github.com/letho1608/t/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-v7.4-blue.svg)](https://github.com/letho1608/t)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Arch](https://img.shields.io/badge/arch-x86--64%20%7C%20ARM64-brightgreen.svg)](#)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)](#)
[![Tests](https://img.shields.io/badge/tests-58%2F58%20ALL--GREEN-success.svg)](#)
[![Self-Hosted](https://img.shields.io/badge/self--hosted-100%25%20pure%20.t-orange.svg)](#)

[English](README.md) | **Tiếng Việt**

[Bắt đầu nhanh](#bắt-đầu-nhanh) • [Đặc tả (SPEC)](SPEC.md) • [API Thư viện chuẩn](docs/STDLIB.md) • [Benchmark](#benchmark) • [Ví dụ](#thư-mục-ví-dụ) • [Công cụ](#công-cụ-phát-triển) • [Đóng góp](CONTRIBUTING.md) • [Giấy phép](#giấy-phép)

</div>

---

## Tổng quan

Ngôn ngữ lập trình **T** kết hợp cú pháp thụt lề gọn gàng với khả năng hỗ trợ nguyên bản cho tensor số đa chiều và vi phân tự động chế độ ngược (reverse-mode automatic differentiation).

Toàn bộ bộ công cụ đều được viết tự chủ bằng chính ngôn ngữ T: trình biên dịch, REPL tương tác, Language Server (LSP), công cụ định dạng mã nguồn, trình quản lý gói và hệ thống kiểm thử.

---

## Ví dụ tiêu biểu

Đoạn mã dưới đây minh họa tensor nguyên bản, phép nhân ma trận đa luồng (`@`) và tính đạo hàm tự động trong T:

```python
import autograd as ag

# Khởi tạo tham số mô hình với chế độ theo dõi gradient
let weights = ag.param(tensor([[0.5, -0.2], [0.1, 0.8]]))
let bias    = ag.param(tensor([[0.0, 0.0]]))
let inputs  = ag.const(tensor([[1.0, 2.0]]))

# Tính lan truyền xuôi qua phép chiếu tuyến tính và hàm kích hoạt GELU
let linear      = ag.add(ag.matmul(inputs, weights), bias)
let activations = ag.gelu(linear)

# Chạy lan truyền ngược để tính gradient trên toàn đồ thị
ag.backward(activations)

print("Weight gradients:", weights.grad)
```

Để xem thêm nhiều ví dụ khác—bao gồm struct, mạng bất đồng bộ (async), xử lý song song và suy luận mô hình ngôn ngữ lớn (LLM Transformer)—hãy xem thư mục [`examples/`](examples/).

---

## Benchmark

Kết quả đo thực tế bằng [`bench/bench.t`](bench/bench.t) so sánh **T v7.4** (`trun` Bytecode VM + x86-64 JIT) với **CPython 3.10.8** trên Intel Core i5-1135G7 @ 2.40 GHz (Windows x86-64, lấy thời gian tốt nhất trong 3 lần chạy, kiểm tra đầu ra khớp hoàn toàn ở mọi bài đo):

| Bài đo | CPython 3.10.8 (ms) | T v7.4 VM + JIT (ms) | T nhanh gấp |
|---|---:|---:|---:|
| Đệ quy `fib(35)` | 272.2 | 16.3 | **16.65x** |
| Vòng lặp 10M (top-level) | 447.6 | 29.2 | **15.31x** |
| Vòng lặp 10M (trong hàm) | 738.8 | 38.8 | **19.06x** |
| Mandelbrot 200×200 | 373.2 | 32.6 | **11.44x** |
| Sàng nguyên tố 100k × 10 | 466.4 | 96.7 | **4.82x** |
| Dict 100k khóa chuỗi | 170.7 | 28.6 | **5.96x** |
| Gọi phương thức (2M `Vec.step`) | 180.7 | 23.3 | **7.75x** |
| Nhân ma trận 150×150 | 2,074.8 | 20.8 | **99.84x** |
| Mạng nơ-ron MLP (2→16→1 XOR) | 831.6 | 250.8 | **3.32x** |
| **Trung bình nhân (GeoMean)** | — | — | **11.70x** |
| **Trung bình cộng (Avg)** | — | — | **20.46x** |

Chạy lại bộ benchmark trên máy của bạn:

```bash
# Windows
.\trun.exe bench\bench.t

# Linux / macOS
./trun bench/bench.t
```

Ngoài ra, khi chạy [`bench/rust_vs_t.t`](bench/rust_vs_t.t) đối đầu trực tiếp với **Native C `-O2`** (baseline tương đương Rust/C native) trên cùng máy Intel Core i5-1135G7:

| Bài đo Hệ thống / Native | T v7.4 | Native C `-O2` | So sánh |
|---|---:|---:|---:|
| Nhân ma trận GEMM (192×192 × 20) | **41.1 ms** | 80.7 ms | **1.96x** |
| Mô phỏng Struct `#[repr(C)]` (100k × 200) | **16.0 ms** | 18.5 ms | **1.16x** |
| Collatz AOT đơn luồng (300k × 5) | **433.6 ms** | 384.2 ms | **0.89x** |
| Collatz Thread Pool 4 luồng vs 1 luồng Native | **139.6 ms** | 384.2 ms | **2.75x** |
| Sắp xếp 500k `i64` (LSD Radix vs `qsort`) | **13.7 ms** | 72.5 ms | **5.28x** |
| Fused Map-Filter-Sum (1M `i64` × 20) | **16.3 ms** | 17.7 ms | **1.08x** |
| Tra cứu Fibonacci `IntMap` 500k phần tử | **2.0 ms** | — | 0 boxing overhead |

---

## Bắt đầu nhanh

Bảng dưới đây tóm tắt các lệnh dòng lệnh phổ biến:

| Tác vụ | Lệnh | Mô tả |
|---|---|---|
| Chạy tệp mã nguồn | `trun app.t` | Biên dịch kịch bản qua `tcomp.tb` và thực thi bằng trình biên dịch JIT. |
| Chạy biểu thức nhanh | `trun -c "print(1 + 2)"` | Đánh giá nhanh biểu thức trong ngữ cảnh thực thi tạm thời. |
| Chạy bytecode | `trun app.tb` | Máy ảo thực thi trực tiếp bytecode đã biên dịch, không tốn thời gian biên dịch lại. |
| Mở REPL | `trun` | Khởi chạy vòng lặp tương tác hỗ trợ nhập nhiều dòng. |
| Biên dịch ra bytecode | `trun tcomp.tb app.t app.tb` | Trình biên dịch tự chủ chuyển mã nguồn T thành tệp bytecode tối ưu. |
| Đóng gói tệp thực thi độc lập | `trun --build-exe app.t app.exe` | Đóng gói máy ảo và bytecode thành một tệp thực thi duy nhất. |
| Biên dịch sang C99 | `trun tools/taot.t --emit-c app.t` | Trình biên dịch AOT chuyển mã nguồn T sang mã nguồn C99 chuẩn tối ưu. |
| Phân tích tĩnh | `trun tools/tcheck.t app.t` | Bộ kiểm tra kiểu dữ liệu và kiểm chứng quy tắc sở hữu bộ nhớ. |

---

## Cài đặt và Biên dịch

### Yêu cầu hệ thống

Dự án yêu cầu một trình biên dịch C tiêu chuẩn và Git:
- **Windows**: Trình biên dịch Microsoft Visual C++ (`cl.exe`), có sẵn trong Visual Studio 2019+ hoặc Build Tools for Visual Studio.
- **Linux và macOS**: GCC (phiên bản 11+) hoặc Clang (phiên bản 13+).

### Biên dịch từ mã nguồn

Clone kho mã nguồn và biên dịch runtime từ nguồn:

```bash
# Clone kho mã nguồn
git clone https://github.com/letho1608/t.git
cd t

# Trên Windows (chạy trong Visual Studio Developer Command Prompt)
vm\build.bat

# Trên Linux hoặc macOS
sh vm/build.sh
```

Kịch bản biên dịch sẽ tạo máy ảo C (`trun` / `trun.exe`), dùng nó để tự biên dịch trình biên dịch (`self/tcomp.t` → `tcomp.tb`) và công cụ REPL (`tools/repl.t` → `trepl.tb`).

### Kiểm thử

Để chạy toàn bộ bộ kiểm thử tự động:

```bash
# Windows
.\trun.exe tools\run_all.t

# Linux / macOS
./trun tools/run_all.t
```

Toàn bộ 58 bộ kiểm thử thành phần và kiểm thử tiêu cực cần báo `[PASS]` và kết thúc với trạng thái `ALL-GREEN`.

---

## Kiến trúc

Kiến trúc runtime của T được thiết kế theo mô-đun:

- **Trình biên dịch tự chủ (Self-Hosted Compiler)**: Frontend và bộ sinh bytecode (`self/tcomp.t`) được viết 100% bằng T, tạo ra bytecode nhất quán trên mọi kiến trúc.
- **Động cơ JIT hai tầng (Dual-Tier JIT)**: Máy ảo tích hợp Method JIT và On-Stack Replacement (OSR) cho cả x86-64 (Win64 và System V ABI) lẫn ARM64 (AArch64 AAPCS64), hỗ trợ hạ cấp mượt về trình thông dịch khi guard thất bại.
- **Tăng tốc phần cứng**: Runtime có thể điều phối SPIR-V 1.0 compute shader qua Vulkan Loader và gọi phép nhân ma trận Tensor Core của NVIDIA thông qua liên kết FFI với cuBLAS và cuDNN.
- **An toàn kiểu & Đồng thời**: Hỗ trợ kiểu dữ liệu đại số (`Result<T, E>` và `Option<T>`) kèm toán tử lan truyền lỗi hậu tố (`?`), bộ kiểm tra mượn/chuyển quyền sở hữu tĩnh (`std/typecheck.t`), struct bố cục C liền kề (`#[repr(C)]`) và các nguyên thủy đồng bộ luồng lock-free.
- **Cấu trúc hiệu năng cao**: Thư viện chuẩn đi kèm thuật toán LSD Radix Sort 8 lượt $O(N)$, vector không đóng hộp liền kề (`VecI64`, `VecF64`), bảng băm Fibonacci (`IntMap`) và thread pool không cấp phát bộ nhớ thừa (`std/thread.t`).

---

## Thư mục ví dụ

Thư mục [`examples/`](examples/) chứa các chương trình hoàn chỉnh có thể chạy ngay:

- [`hello_tour.t`](examples/hello_tour.t): Tổng quan cú pháp ngôn ngữ: biến, struct, toán tử bit, tham số mặc định và xử lý ngoại lệ.
- [`neural_xor.t`](examples/neural_xor.t): Huấn luyện mạng nơ-ron 2 lớp giải bài toán XOR phi tuyến bằng autograd và SGD.
- [`data_pipeline.t`](examples/data_pipeline.t): Luồng xử lý dữ liệu đọc CSV, lọc regex, tổng hợp thống kê và xuất JSON.
- [`raytracer_ascii.t`](examples/raytracer_ascii.t): Trình dò tia 3D (raytracer) kết xuất hình cầu đổ bóng bằng ký tự ASCII trên terminal.
- [`llm_inference.t`](examples/llm_inference.t): Suy luận Transformer tự hồi quy với RMSNorm, RoPE, KV-Cache, GQA và SwiGLU.
- [`particle_sim_cstruct.t`](examples/particle_sim_cstruct.t): Mô phỏng 50,000 hạt dùng mảng struct `#[repr(C)]` không sao chép và SIMD `axpy_f64`.
- [`parallel_compute.t`](examples/parallel_compute.t): Thread pool 4 luồng, `VecI64` LSD Radix Sort, fused iterator và Fibonacci `IntMap`.
- [`systems_result_pipeline.t`](examples/systems_result_pipeline.t): Pipeline xử lý dữ liệu an toàn dùng `Result<T, E>`, `Option<T>`, toán tử `?` và `except as e`.
- [`aot_native_accel.t`](examples/aot_native_accel.t): Biên dịch nóng AOT sang mã C99 native và so sánh trực tiếp với VM + JIT.
- [`signal_fft_tensor.t`](examples/signal_fft_tensor.t): Phân tích phổ tần số DFT bằng tensor đa chiều nguyên bản và phép nhân ma trận `@`.

Chạy một ví dụ bất kỳ:

```bash
trun examples/hello_tour.t
trun examples/neural_xor.t
trun examples/llm_inference.t
```

---

## Công cụ phát triển

Kho mã nguồn đi kèm bộ công cụ phát triển đầy đủ viết bằng T:

- **REPL tương tác** (`trun`): Giao diện dòng lệnh hỗ trợ chạy biểu thức và định nghĩa nhiều dòng.
- **Trình gỡ lỗi tương tác** (`trun -d app.tb`): Gỡ lỗi từng bước, đặt điểm dừng, xem ngăn xếp và mã disassembly.
- **Kiểm tra kiểu & quyền sở hữu tĩnh** (`tools/tcheck.t`): Kiểm tra chú thích kiểu và ràng buộc vòng đời bộ nhớ.
- **Định dạng mã nguồn** (`tools/ffmt.t`): Định dạng mã nguồn chuẩn hóa 4 dấu cách thụt lề.
- **Linter tĩnh** (`tools/tlint.t`): Kiểm tra cú pháp, thụt lề, khoảng trắng thừa, code chết và biến che tên builtin (`--check`, `--fix`, `--json`).
- **Trình sinh tài liệu API** (`tools/tdoc.t`): Trích xuất comment tài liệu và chữ ký hàm ra Markdown (sinh sẵn [`docs/STDLIB.md`](docs/STDLIB.md)).
- **Công cụ Benchmark thống kê** (`tools/tbench.t`): Đo micro-benchmark có warmup, thống kê median/p95, lưu baseline JSON và phát hiện tụt hiệu năng.
- **Differential Fuzzer** (`tools/tfuzz.t`): Tự sinh ngẫu nhiên chương trình T hợp lệ và đối chiếu kết quả từng byte giữa VM + JIT và Self-hosted Evaluator.
- **Profiler hiệu năng** (`tools/tprof.t`): Đo tách bạch thời gian biên dịch, kích thước bytecode và thời gian chạy cold/warm (`--json`).
- **Language Server** (`tools/tlsp.t`): Triển khai LSP hỗ trợ báo lỗi, gợi ý hoàn thành mã, tài liệu hover, nhảy tới định nghĩa và đổi tên biểu tượng.
- **Trình quản lý gói** (`tools/tpkg.t`): Hỗ trợ khởi tạo dự án, đóng gói, khóa phiên bản SHA-256 (`lock` / `verify`) và chạy kiểm thử.
- **Tiện ích mở rộng VS Code** (`editors/vscode/`): Tô màu cú pháp và tích hợp LSP cho Visual Studio Code.

---

## Cấu trúc kho mã nguồn

```text
.github/workflows/   Quy trình tích hợp liên tục CI (Linux và Windows)
bench/               Kịch bản đo hiệu năng so với Python và Rust
editors/vscode/      Tiện ích mở rộng VS Code và TextMate grammar
examples/            Các chương trình ví dụ chạy trực tiếp
self/                Trình biên dịch tự chủ và trình đánh giá cây cú pháp
std/                 Thư viện chuẩn (math, os, net, async, tensor, GPU)
tests/               Bộ kiểm thử tự động cho runtime, JIT và thư viện chuẩn
tools/               Công cụ phát triển (REPL, LSP server, formatter, package manager)
vm/                  Mã nguồn máy ảo bằng C, trình biên dịch JIT và kịch bản build
tcomp.tb             Bytecode trình biên dịch dựng sẵn để tự khởi tạo (bootstrap)
LICENSE              Giấy phép mã nguồn mở MIT
README.md            Tài liệu giới thiệu (Tiếng Anh)
README.vi.md         Tài liệu giới thiệu (Tiếng Việt)
```

---

## Cộng đồng và Đóng góp

Dự án luôn chào đón đóng góp từ cộng đồng lập trình viên. Vui lòng tham khảo các tài liệu sau trước khi đóng góp:

- [Hướng dẫn đóng góp (Contributing Guide)](CONTRIBUTING.md): Quy trình biên dịch, quy ước mã nguồn và hướng dẫn mở Pull Request.
- [Chính sách bảo mật (Security Policy)](SECURITY.md): Hướng dẫn báo cáo lỗ hổng bảo mật.
- [Lịch sử thay đổi (Changelog)](CHANGELOG.md): Chi tiết thay đổi qua từng phiên bản.

---

## Giấy phép

Dự án ngôn ngữ lập trình T được phát hành theo [Giấy phép MIT](LICENSE).
