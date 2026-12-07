<div align="center">

# The T Programming Language

**A self-hosted programming language featuring native multi-dimensional tensors, dual x86-64 and ARM64 JIT compilers, and an integrated autograd engine.**

[![CI](https://github.com/letho1608/t/actions/workflows/ci.yml/badge.svg)](https://github.com/letho1608/t/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-v7.4-blue.svg)](https://github.com/letho1608/t)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Arch](https://img.shields.io/badge/arch-x86--64%20%7C%20ARM64-brightgreen.svg)](#)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)](#)
[![Tests](https://img.shields.io/badge/tests-58%2F58%20ALL--GREEN-success.svg)](#)
[![Self-Hosted](https://img.shields.io/badge/self--hosted-100%25%20pure%20.t-orange.svg)](#)

**English** | [Tiếng Việt](README.vi.md)

[Quick Start](#quick-start) • [Specification](SPEC.md) • [Stdlib API](docs/STDLIB.md) • [Benchmarks](#benchmarks) • [Examples](#examples) • [Tooling](#developer-tooling) • [Contributing](CONTRIBUTING.md) • [License](#license)

</div>

---

## Overview

The T programming language combines indentation-based syntax with native support for multi-dimensional numeric tensors and reverse-mode automatic differentiation.

The entire toolchain is self-hosted: the compiler, interactive REPL, language server, code formatter, package manager, and test harness are implemented directly in T.

---

## Showcase

The snippet below demonstrates first-class tensors, multi-threaded matrix multiplication (`@`), and automatic differentiation in T:

```python
import autograd as ag

# Initialize model parameters with gradient tracking enabled
let weights = ag.param(tensor([[0.5, -0.2], [0.1, 0.8]]))
let bias    = ag.param(tensor([[0.0, 0.0]]))
let inputs  = ag.const(tensor([[1.0, 2.0]]))

# Compute the forward pass through projection and GELU activation
let linear      = ag.add(ag.matmul(inputs, weights), bias)
let activations = ag.gelu(linear)

# Execute the backward pass to calculate gradients across the graph
ag.backward(activations)

print("Weight gradients:", weights.grad)
```

For more language samples—including structs, async networking, parallel reductions, and LLM Transformer inference—explore the [`examples/`](examples/) directory.

---

## Benchmarks

Measured with [`bench/bench.t`](bench/bench.t) comparing **T v7.4** (`trun` Bytecode VM + x86-64 JIT) against **CPython 3.10.8** on an Intel Core i5-1135G7 @ 2.40 GHz (Windows x86-64, best of 3 runs, output verified identical across all cases):

| Benchmark | CPython 3.10.8 (ms) | T v7.4 VM + JIT (ms) | Speedup |
|---|---:|---:|---:|
| Recursive `fib(35)` | 272.2 | 16.3 | **16.65x** |
| 10M Loop (top-level) | 447.6 | 29.2 | **15.31x** |
| 10M Loop (function) | 738.8 | 38.8 | **19.06x** |
| Mandelbrot 200×200 | 373.2 | 32.6 | **11.44x** |
| Sieve of Eratosthenes 100k × 10 | 466.4 | 96.7 | **4.82x** |
| Dict 100k string keys | 170.7 | 28.6 | **5.96x** |
| Method dispatch (2M `Vec.step`) | 180.7 | 23.3 | **7.75x** |
| Matrix multiplication 150×150 | 2,074.8 | 20.8 | **99.84x** |
| MLP Neural Net (2→16→1 XOR) | 831.6 | 250.8 | **3.32x** |
| **Geometric Mean** | — | — | **11.70x** |
| **Arithmetic Mean** | — | — | **20.46x** |

To reproduce these results locally:

```bash
# Windows
.\trun.exe bench\bench.t

# Linux / macOS
./trun bench/bench.t
```

Additional native/AOT comparison scripts are available in [`bench/`](bench/). Running [`bench/rust_vs_t.t`](bench/rust_vs_t.t) against a **Native C `-O2`** baseline on the same Intel Core i5-1135G7:

| Systems / Native Benchmark | T v7.4 | Native C `-O2` | Speedup |
|---|---:|---:|---:|
| Matrix Multiplication (192×192 × 20) | **41.1 ms** | 80.7 ms | **1.96x** |
| `#[repr(C)]` Struct Simulation (100k × 200) | **16.0 ms** | 18.5 ms | **1.16x** |
| Collatz AOT Single-Core (300k × 5) | **433.6 ms** | 384.2 ms | **0.89x** |
| Collatz 4-Thread Pool vs 1-Core Base | **139.6 ms** | 384.2 ms | **2.75x** |
| Unboxed Sort 500k `i64` (LSD Radix vs `qsort`) | **13.7 ms** | 72.5 ms | **5.28x** |
| Fused Map-Filter-Sum (1M `i64` × 20) | **16.3 ms** | 17.7 ms | **1.08x** |
| Fibonacci `IntMap` 500k Lookups | **2.0 ms** | — | 0 boxing overhead |

---

## Quick Start

The table below outlines common command-line operations:

| Task | Command | Description |
|---|---|---|
| Run a source file | `trun app.t` | The runtime compiles the script via `tcomp.tb` and executes it using the JIT compiler. |
| Evaluate a one-liner | `trun -c "print(1 + 2)"` | The runtime evaluates the expression in a temporary execution context. |
| Execute bytecode | `trun app.tb` | The virtual machine executes compiled bytecode immediately with zero compilation startup cost. |
| Start the REPL | `trun` | The runtime starts an interactive read-eval-print loop with multi-line editing support. |
| Compile to bytecode | `trun tcomp.tb app.t app.tb` | The self-hosted compiler transforms source code into an optimized bytecode binary. |
| Build standalone executable | `trun --build-exe app.t app.exe` | The tool bundles the virtual machine and bytecode into a single standalone binary. |
| Transpile to C99 | `trun tools/taot.t --emit-c app.t` | The AOT compiler converts T source code into optimized standard C99 source files. |
| Static analysis | `trun tools/tcheck.t app.t` | The type checker verifies type annotations and checks memory ownership invariants. |

---

## Installation and Building

### System Requirements

The project requires a standard C compiler and Git:
- **Windows**: The Microsoft Visual C++ compiler (`cl.exe`), available via Visual Studio 2019+ or the Build Tools for Visual Studio.
- **Linux and macOS**: GCC (version 11+) or Clang (version 13+).

### Building from Source

To clone the repository and compile the runtime from source:

```bash
# Clone the repository
git clone https://github.com/letho1608/t.git
cd t

# On Windows (inside a Visual Studio Developer Command Prompt)
vm\build.bat

# On Linux or macOS
sh vm/build.sh
```

The build script compiles the C virtual machine (`trun` / `trun.exe`), uses it to bootstrap the compiler (`self/tcomp.t` → `tcomp.tb`), and builds the REPL tool (`tools/repl.t` → `trepl.tb`).

### Verification

To run the complete test suite:

```bash
# Windows
.\trun.exe tools\run_all.t

# Linux / macOS
./trun tools/run_all.t
```

All 58 subsystem and negative test suites must report `[PASS]` and conclude with an `ALL-GREEN` status.

---

## Architecture

The T runtime architecture consists of several modular subsystems:

- **Self-Hosted Compiler**: The compiler frontend and bytecode generator (`self/tcomp.t`) are implemented in pure T and produce deterministic bytecode output across architectures.
- **Dual-Tier JIT Engine**: The virtual machine incorporates Method JIT and On-Stack Replacement (OSR) compilers for x86-64 (Win64 and System V ABIs) and ARM64 (AArch64 AAPCS64). Execution paths deoptimize smoothly to the interpreter upon guard failure.
- **Hardware Acceleration**: The runtime dispatches SPIR-V 1.0 compute shaders through the Vulkan Loader and drives NVIDIA Tensor Core GEMM operations via cuBLAS and cuDNN foreign function bindings.
- **Type Safety and Concurrency**: The language provides algebraic data types (`Result<T, E>` and `Option<T>`) with postfix error propagation (`?`), a static borrow and move checker (`std/typecheck.t`), contiguous C-layout structs (`#[repr(C)]`), and lock-free thread coordination primitives.
- **High-Performance Primitives**: The standard library includes an 8-pass $O(N)$ LSD Radix Sort, unboxed contiguous vectors (`VecI64`, `VecF64`), multiplicative Fibonacci hash maps (`IntMap`), and a zero-allocation native thread pool (`std/thread.t`).

---

## Examples

The [`examples/`](examples/) directory contains complete, runnable programs demonstrating language capabilities:

- [`hello_tour.t`](examples/hello_tour.t): A tour of language syntax, covering variables, structs, bitwise operations, default arguments, and exception handling.
- [`neural_xor.t`](examples/neural_xor.t): Training a two-layer neural network on the nonlinear XOR problem using autograd and SGD.
- [`data_pipeline.t`](examples/data_pipeline.t): A data processing pipeline performing CSV parsing, regex filtering, statistical aggregation, and JSON export.
- [`raytracer_ascii.t`](examples/raytracer_ascii.t): A 3D raytracer rendering a shaded sphere in ASCII art to the terminal.
- [`llm_inference.t`](examples/llm_inference.t): Autoregressive Transformer inference featuring RMSNorm, RoPE, KV-Cache, GQA, and SwiGLU.
- [`particle_sim_cstruct.t`](examples/particle_sim_cstruct.t): Zero-copy `#[repr(C)]` 50,000-particle physics simulation using SIMD `axpy_f64`.
- [`parallel_compute.t`](examples/parallel_compute.t): Native 4-thread pool, unboxed `VecI64` LSD Radix Sort, fused iterators, and Fibonacci `IntMap`.
- [`systems_result_pipeline.t`](examples/systems_result_pipeline.t): Safe systems data pipeline with `Result<T, E>`, `Option<T>`, postfix `?`, and `except as e`.
- [`aot_native_accel.t`](examples/aot_native_accel.t): Hot AOT compilation to native C99 compared live against VM + JIT.
- [`signal_fft_tensor.t`](examples/signal_fft_tensor.t): Discrete Fourier Transform spectrum analysis via native multi-dimensional tensors and `@` matmul.

To run any example:

```bash
trun examples/hello_tour.t
trun examples/neural_xor.t
trun examples/llm_inference.t
```

---

## Developer Tooling

The repository ships with an integrated development toolchain written in T:

- **Interactive REPL** (`trun`): A command-line shell supporting expression evaluation and multi-line definitions.
- **Interactive Debugger** (`trun -d app.tb`): A step-level debugger supporting breakpoints, stack inspection, and disassembly display.
- **Static Type & Borrow Checker** (`tools/tcheck.t`): An analyzer checking type annotations and enforcing lifetime invariants.
- **Code Formatter** (`tools/ffmt.t`): An idempotent source formatter enforcing canonical 4-space indentation.
- **Static Linter** (`tools/tlint.t`): Checks syntax, indentation, trailing whitespace, unreachable code, and shadowed builtins (`--check`, `--fix`, `--json`).
- **API Doc Generator** (`tools/tdoc.t`): Extracts doc-comments and signatures into Markdown (generates [`docs/STDLIB.md`](docs/STDLIB.md)).
- **Statistical Benchmark Runner** (`tools/tbench.t`): Micro-benchmark harness with warmup, median/p95 stats, and JSON baseline regression detection.
- **Differential Fuzzer** (`tools/tfuzz.t`): Generates random valid T programs and verifies byte-for-byte parity between VM + JIT and the self-hosted evaluator.
- **Execution Profiler** (`tools/tprof.t`): Measures compile time, bytecode size, and cold/warm run timings (`--json`).
- **Language Server** (`tools/tlsp.t`): An LSP implementation providing diagnostics, autocomplete, definition lookup, hover docs, and symbol renaming.
- **Package Manager** (`tools/tpkg.t`): A dependency manager supporting project initialization, packaging, SHA-256 lockfiles (`lock` / `verify`), and testing.
- **VS Code Extension** (`editors/vscode/`): Syntax highlighting and LSP integration for Visual Studio Code.

---

## Repository Layout

```text
.github/workflows/   Continuous integration workflows (Linux and Windows)
bench/               Performance benchmark scripts versus Python and Rust
editors/vscode/      Visual Studio Code extension and TextMate grammar
examples/            Runnable example programs (neural nets, raytracing, pipelines)
self/                Self-hosted compiler and tree-walking evaluator
std/                 Standard library modules (math, os, net, async, tensors, GPU)
tests/               Automated test suites covering runtime, JIT, and stdlib
tools/               Developer tools (REPL, LSP server, formatter, package manager)
vm/                  Virtual machine source in C, JIT compilers, and build scripts
tcomp.tb             Pre-bootstrapped compiler bytecode for initial self-hosting
LICENSE              MIT license declaration
README.md            Project overview and documentation
```

---

## Community and Contributing

We welcome contributions from developers worldwide. Please consult the following documents before contributing:

- [Contributing Guide](CONTRIBUTING.md): Build procedures, coding conventions, and pull request guidelines.
- [Security Policy](SECURITY.md): Instructions for reporting security vulnerabilities.
- [Changelog](CHANGELOG.md): Historical record of changes across versions.

---

## License

The T programming language project is distributed under the terms of the [MIT License](LICENSE).
