# The T Programming Language Specification

**Version:** 7.4  
**Status:** Reference Specification (Self-Hosted Runtime & Compiler)  
**License:** MIT  

---

## Table of Contents

1. [Overview and Execution Model](#1-overview-and-execution-model)
2. [Lexical Structure](#2-lexical-structure)
3. [Types and Values](#3-types-and-values)
4. [Expressions and Operators](#4-expressions-and-operators)
5. [Statements and Control Flow](#5-statements-and-control-flow)
6. [Functions, Closures, and Builtins](#6-functions-closures-and-builtins)
7. [Modules and Imports](#7-modules-and-imports)
8. [Static Type Checking, Ownership, and Memory Model](#8-static-type-checking-ownership-and-memory-model)
9. [Tensors, Autograd, and Hardware Acceleration](#9-tensors-autograd-and-hardware-acceleration)
10. [Virtual Machine, JIT, AOT, and Security Model](#10-virtual-machine-jit-aot-and-security-model)
11. [Standard Library Overview](#11-standard-library-overview)

---

## 1. Overview and Execution Model

T is an indentation-based, self-hosted programming language designed to combine concise high-level ergonomics with native multi-dimensional tensors, dual-tier JIT compilation, AOT C99/Rust transpilation, and low-level systems primitives.

A T program can be executed through four sanctioned paths:

1. **Direct Source Execution (`trun app.t`):** The runtime invokes the pre-bootstrapped self-hosted compiler (`tcomp.tb`, compiled from `self/tcomp.t`) to emit deterministic bytecode (`.tb`), validates the bytecode, and executes it on the C virtual machine with JIT acceleration.
2. **Pre-compiled Bytecode (`trun app.tb`):** The virtual machine verifies and executes `.tb` bytecode directly with zero compilation startup cost.
3. **Standalone Executable (`trun --build-exe app.t app.exe`):** Bundles the VM binary and compiled bytecode into a single self-contained executable.
4. **AOT Transpilation (`trun tools/taot.t --emit-c|--emit-rs app.t` or `std/aot.t`):** Emits native C99 or Rust source code and optionally compiles/loads native shared libraries (`.dll` / `.so`) at runtime via FFI.

---

## 2. Lexical Structure

### 2.1 Encoding and Indentation
- Source files are UTF-8 encoded text with extension `.t`.
- Block structure is defined by indentation (canonical style: **4 spaces** per level, enforced by `tools/ffmt.t`). Tabs and inconsistent indentation are rejected by the parser/linter.
- Single-line comments begin with `#` and extend to the end of the line.

### 2.2 Statement Boundaries
- Newlines terminate statements unless enclosed within balanced `(...)`, `[...]`, or `{...}`.
- A line beginning with a prefix or binary operator (`-`, `+`, `*`, `[`, `(`, etc.) starts a **new statement** rather than continuing the previous line's expression (since v7.4).

### 2.3 Keywords
Reserved keywords (from `self/lex.t`):

```text
Control & Declarations:
  let  mut  fn  return  if  elif  else  for  in  while  break  continue
  switch  case  default  try  except  finally  raise  with  yield
  struct  trait  import  from  as  async  await

Literals & Logic:
  true  false  nil  and  or  not

Core Language Builtins (first-class values since v7.4):
  print  tensor  range  len  str  int  float  type  dict  keys
  open  read  write  close  ord  chr  argv  assert  mem  f64bits
  abs  round  min  max  sum  any  all  sort  reversed  enumerate  zip  map  filter
```

Additional soft builtins (`list`, `sorted`, `divmod`, `pow`, `hex`, `bin`, `oct`, `format`, `load`) are available globally and may be shadowed by user bindings.

### 2.4 Literals and F-Strings
- **Integers:** 64-bit signed decimal literals (`42`, `-7`), hex/bin/oct conversions via `int(s, base)` and `hex`/`bin`/`oct`.
- **Floats:** IEEE-754 64-bit floating-point literals (`3.14`, `1e-5`).
- **Strings:** Single-quoted (`'...'`) or double-quoted (`"..."`) with escape sequences `\n`, `\t`, `\r`, `\\`, `\"`, `\'`.
- **Formatted Strings (f-strings):** `f"value = {expr}"` and `f"{expr:spec}"` where `spec` follows the format-spec mini-language: `[[fill]align][sign][#][0][width][,][.precision][type]` supporting `s d x X o b f F e E g G %`. Literal braces are escaped as `{{` and `}}`.

---

## 3. Types and Values

| Type | Runtime Representation | Notes |
|---|---|---|
| `nil` | Singleton null value | Default return value of functions without `return` |
| `bool` | `true` / `false` | Truthiness: `false`, `nil`, `0`, `0.0`, `""`, `[]`, `{}` are falsy |
| `int` | 64-bit signed integer (`int64_t`) | Unboxed inside JIT hot loops and `VecI64` |
| `float` | 64-bit IEEE-754 (`double`) | Unboxed inside JIT hot loops and `VecF64` |
| `str` | Immutable UTF-8 byte string | Supports indexing, negative indices, slicing, repetition (`"a" * 3`), and rich methods |
| `list` | Growable dynamic array | Supports negative indices, slicing, repetition, `append`, `pop`, `sort`, `reverse`, `copy`, `remove`, `count` |
| `dict` | Insertion-preserving hash map | Supports `.has(k)`, `.get(k, d)`, `.pop(k[, d])`, `.update(o)`, `.setdefault(k, d)`, `.copy()`, `.keys()` |
| `fn` | First-class function or lexical closure | Supports default parameters, lambdas (`fn(x): x + 1`), and passing builtins as values |
| `struct` | Named record type with methods | Supports operator overloading (`__add__`, `__sub__`, `__mul__`, `__matmul__`) |
| `tensor` | Multi-dimensional numeric array | Supports `f64`, `f32`, `f16`, `bf16`, `i32`, `i8`; multi-axis slicing & `@` matmul |
| `Result<T, E>` | Algebraic sum type (`Ok(v)` / `Err(e)`) | Provided by `std/result.t`, supports postfix `?` propagation |
| `Option<T>` | Algebraic sum type (`Some(v)` / `None()`) | Provided by `std/result.t`, supports postfix `?` propagation |
| `#[repr(C)]` | Contiguous C-layout struct array | Provided by `std/cstruct.t`, zero-copy FFI & SIMD `axpy_f64` |

---

## 4. Expressions and Operators

### 4.1 Operator Precedence (highest to lowest)
1. Primary literals, `(expr)`, `[...]`, `{...}`, attribute `.x`, indexing `a[i]`, call `f(...)`, postfix `?`
2. Unary `-`, `+`, `~`, `not`
3. Multiplicative `*`, `/`, `//`, `%`, `@` (matrix multiplication)
4. Additive `+`, `-`
5. Bitwise shifts `<<`, `>>`
6. Bitwise `&`, `^`, `|`
7. Comparisons `==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in` (including **chained comparisons** `a <= b < c`)
8. Logical `and`
9. Logical `or`
10. Conditional ternary `then_expr if cond else else_expr`

### 4.2 Floor Division and Modulo Semantics
- `/` always returns `float`.
- `//` and `//=` perform Python-style **floor division** toward $-\infty$ for both integers and floats.
- `%` follows matching floor-modulo semantics. Both VM/JIT and AOT (`std/aot.t`) preserve identical semantics for negative operands.

### 4.3 Chained Comparisons
Expressions of the form `a < b <= c` desugar to `(a < b) and (b <= c)`. Middle operands must be side-effect-free expressions.

### 4.4 Indexing and Slicing
- Negative indices (`xs[-1]`, `s[-2]`, `t[-1, -1]`) index from the end (`len + idx`).
- Slicing supports `[start:end]` and `[start:end:step]` on lists, strings, and multi-axis tensors (`t[0:2, 1:3]`, `t[::-1, 0]`).
- Out-of-bounds access raises a runtime error cleanly without undefined memory reads.

### 4.5 Destructuring Assignment
- Sequence unpacking: `a, b = pair` and swap `a, b = b, a`.
- Starred targets: `first, *rest = xs`, `head, *mid, tail = xs`.
- Mismatched lengths raise `unpack: expected N values`.

---

## 5. Statements and Control Flow

### 5.1 Bindings
- Immutable binding: `let x = 10` or `x = 10` (with optional type annotation `let x: int = 10`).
- Mutable binding: `mut i = 0` (required for variables reassigned in loops or scopes).
- Compound assignments: `+=`, `-=`, `*=`, `/=`, `//=`, `%=`.

### 5.2 Branching and Loops
- `if cond:` / `elif cond:` / `else:`
- `switch expr:` / `case val:` / `default:`
- `while cond:` with `break` and `continue`
- `for item in iterable:` (supports `range(n)`, `range(a, b, step)`, lists, dicts, generators, destructuring)

### 5.3 Exceptions and Resource Management
- `try:` / `except:` / `except "pattern":` / `except as e:` / `except "pattern" as e:` / `finally:`
- `raise "message"` raises a runtime error.
- `with expr as name:` guarantees deterministic cleanup (`__exit__` / `.close()` / `.free()`) when leaving scope, used heavily for `cstruct`, `vec`, `fastmap`, `mmap`, and `aot` resources.

### 5.4 Generators and Async
- `yield expr` turns a function into a lazy generator.
- `async fn` and `await` run on the cooperative event loop in `std/async.t` alongside non-blocking sockets in `std/net.t`.

---

## 6. Functions, Closures, and Builtins

```python
fn add(a: int, b: int = 1) -> int:
    return a + b
```

- Functions may declare optional parameter and return type annotations (`: type`, `-> type`) checked by `std/typecheck.t` / `tools/tcheck.t` and used by `std/aot.t` for native C99/Rust code generation.
- Lexical closures capture outer variables safely.
- Keyword builtins (`len`, `abs`, `str`, `int`, etc.) are first-class values and can be passed directly to higher-order functions (`map(len, words)`, `sorted(items, abs)`).

### Standard Methods
- **`str`:** `strip`, `lstrip`, `rstrip`, `split(sep[, maxsplit])`, `splitlines`, `join`, `find`, `rfind`, `index`, `replace`, `startswith`, `endswith`, `upper`, `lower`, `title`, `capitalize`, `count`, `ljust`, `rjust`, `center`, `zfill`, `partition`, `isdigit`, `isalpha`, `isalnum`, `isspace`.
- **`list`:** `append`, `pop`, `remove`, `reverse`, `count`, `copy`, `sort([key])`, `.len`.
- **`dict`:** `has`, `get`, `pop`, `update`, `setdefault`, `copy`, `keys`, `.len`.

---

## 7. Modules and Imports

- `import mod` or `import mod as alias` resolves modules from `std/`, `self/`, or the workspace root.
- `from mod import name` imports specific symbols.
- `load("mod")` dynamically loads a compiled `.tb` module at runtime.
- The VM automatically caches/rebuilds `.tb` bytecode for imported `.t` modules when missing or stale.

---

## 8. Static Type Checking, Ownership, and Memory Model

### 8.1 Static Analysis (`std/typecheck.t` / `tools/tcheck.t`)
T supports gradual typing with a dedicated static analyzer (`trun tools/tcheck.t file.t`) that checks:
- **Type compatibility** across variable assignments, binary operations, function calls, and return statements (`TypeError`).
- **Move and Borrow safety** (`BorrowError`): detects use-after-move and use-after-close/free on owned resources.
- **Exhaustiveness checks** on `Result` / `Option` / `switch` patterns.

### 8.2 Memory Management
- High-level managed objects (`str`, `list`, `dict`, closures, structs) are managed by the VM's mark-and-sweep garbage collector (`vm/tvm.c`).
- Performance-critical and systems data structures bypass GC boxing completely:
  - `VecI64` / `VecF64` (`std/vec.t`): contiguous 8-byte unboxed buffers with fused map-filter-sum iterators and 8-pass $O(N)$ LSD Radix Sort.
  - `IntMap` (`std/fastmap.t`): open-addressing Fibonacci hash map with zero boxing overhead.
  - `#[repr(C)]` arrays (`std/cstruct.t`): deterministic C-ABI memory layout freed deterministically via `with ... as ...:` or `.free()`.

---

## 9. Tensors, Autograd, and Hardware Acceleration

### 9.1 Native Tensors
- Created via `tensor([[1.0, 2.0], [3.0, 4.0]])`, `zeros`, `ones`, `full`, `arange`.
- Supported numeric layouts: `f64`, `f32`, `f16`, `bf16`, `i32`, `i8`.
- Multi-threaded matrix multiplication via `@` (cache-blocked GEMM in `vm/tensor_impl.h`).

### 9.2 Automatic Differentiation (`std/autograd.t`)
- Reverse-mode dynamic computation graph with `ag.param`, `ag.const`, `ag.matmul`, `ag.add`, `ag.gelu`, `ag.relu`, `ag.softmax`, `ag.backward`, and fused backward kernels.

### 9.3 GPU and LLM Inference
- **Vulkan (`std/vulkan.t`):** Dispatches SPIR-V 1.0 compute shaders via the system Vulkan loader.
- **CUDA / cuBLAS / cuDNN (`std/cuda.t`, `std/cublas.t`, `std/cudnn.t`):** Offloads tensor GEMM and deep-learning kernels to NVIDIA GPUs via FFI.
- **LLM Stack (`std/transformer.t`, `std/gguf.t`, `std/safetensors.t`, `std/mmap.t`, `std/quant.t`):** Zero-copy memory-mapped weight loading and quantized (`FP16`, `BF16`, `Q8_0`, `Q4_0`) autoregressive Transformer inference (RMSNorm, RoPE, KV-Cache, GQA, SwiGLU).

---

## 10. Virtual Machine, JIT, AOT, and Security Model

### 10.1 Dual-Tier JIT Architecture
- **Interpreter (`vm/tvm.c`):** Stack/register hybrid bytecode VM with inline caches for globals, methods, and dictionaries.
- **Method JIT & On-Stack Replacement (OSR):**
  - **x86-64 (`vm/jit_x64.c`):** Supports both Win64 and System V AMD64 ABIs.
  - **ARM64 (`vm/jit_arm64.c`):** Emits AArch64 machine code following AAPCS64.
- **Deoptimization Guards:** When a runtime invariant fails (e.g., type change or negative index), JIT code cleanly deoptimizes back to the interpreter with identical observable semantics.

### 10.2 AOT Compilation (`std/aot.t` & `tools/taot.t`)
- Compiles typed T functions to standalone C99 (`--emit-c`) or Rust (`--emit-rs`) source code, preserving floor-division/modulo semantics and supporting raw pointer/array arithmetic.

### 10.3 Runtime Security Hardening
- **Bytecode Verification:** All `.tb` files undergo structural and bounds verification before execution.
- **Safe Process Spawning:** `os.run(argv_list)` executes processes directly via OS argv arrays without shell expansion, preventing command-injection vulnerabilities.
- **Archive Safety:** Archive extraction rejects path traversal (`..`) entries.

---

## 11. Standard Library Overview

The standard library (`std/`, 32 pure-T modules) is organized into six domains:

| Domain | Modules |
|---|---|
| **Core & Data** | `math`, `random`, `re`, `json`, `csv`, `base64`, `sqlite`, `time`, `path`, `os` |
| **Systems & Performance** | `result`, `typecheck`, `cstruct`, `vec`, `fastmap`, `thread`, `mmap`, `ffi`, `aot` |
| **Networking & Async** | `net`, `async`, `http` |
| **AI & Deep Learning** | `ai`, `autograd`, `transformer`, `gguf`, `safetensors`, `quant` |
| **GPU Acceleration** | `vulkan`, `cuda`, `cublas`, `cudnn` |

For detailed per-function API documentation, see [`docs/STDLIB.md`](docs/STDLIB.md) (auto-generated by `tools/tdoc.t`).
