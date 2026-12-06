# 02 — Metal GPU Programming in Mojo

> **Goal of this lesson:** Understand how Apple Silicon's GPU executes thousands of threads concurrently, how Mojo compiles `def` functions straight into Metal shaders, and the three core GPU patterns powering this entire codebase.

---

## 1. The Apple Silicon Metal Execution Model

Unlike a CPU (a few fast cores optimized for sequential logic and big caches), an Apple Silicon GPU executes **thousands of tiny threads in parallel** organized in a 3-level hierarchy:

```mermaid
flowchart LR
    GRID["Grid (all work for one kernel launch)<br/>size = grid_dim blocks"] --> TG["Threadgroup (Block)<br/>up to ~1024 threads sharing fast ~32KB on-chip SRAM"]
    TG --> TH["Thread<br/>private registers, reads thread_idx / block_idx / block_dim"]
    UNIFIED[("Apple Silicon Unified Memory<br/>CPU & GPU share physical DRAM — zero PCIe copies, just gpu sync")] -.-> GRID
```

### Memory Hierarchy Speed Intuition
| Memory Tier | Visible To | Relative Latency | How We Allocate It in Mojo |
|---|---|---|---|
| **Registers** (`var acc: Float32`) | 1 thread | ~1 cycle (fastest!) | Normal local `var` inside a kernel |
| **Threadgroup / Shared Memory** | All threads in 1 block | ~5–10× faster than global | `stack_allocation[N, Float32, address_space = AddressSpace.SHARED]()` |
| **Global Device Memory** | Every block & host CPU | Slowest (bandwidth bound!) | `GpuTensor` / `DeviceBuffer[DType.float32]` via `ctx.enqueue_create_buffer` |

**Golden Rule of GPU Performance:** *Minimize reads from Global Memory, synchronize threads cleanly within Threadgroup Shared Memory via `barrier()`, and do as much math as possible in Thread Registers!*

---

## 2. Mojo GPU Idioms & Gotchas (`tensor.mojo`)

Mojo's `max.gpu` compiles ordinary `def` kernels via Apple Intermediate Representation (AIR) + Xcode's Metal toolchain. Keep these five Metal rules in mind when reading any kernel in `src/nanogpt/kernels/`:

1. **No `fn` needed; use `def` kernels:** Every Metal kernel is a plain `def _my_kernel(...)` launched via `ctx.enqueue_function[_my_kernel](..., grid_dim=..., block_dim=...)`.
2. **Buffers arrive as raw Pointers:** Pass a `GpuTensor.device_buffer` to `enqueue_function`; inside the kernel it binds as `Pointer[Float32, ImmutAnyOrigin]` (read-only) or `Pointer[Float32, MutAnyOrigin]` (read-write).
3. **Explicit pointer indexing:** Index elements with `ptr[unsafe_offset=idx]`. Every thread checks bounds (`if idx < Int(n):`) because `grid_dim` rounds up to multiples of `block_dim`.
4. **Scalar integers MUST be `Int32`:** Mojo `Int` width depends on host/pointer target, so `DevicePassable` scalar arguments (dimensions, batch offsets, strides) are passed as `Int32(...)` and cast back via `Int(n)` inside the kernel.
5. **Compile-time specialization (`comptime if`):** Zero-cost boolean parameters like `_matmul_kernel[trans_a: Bool, trans_b: Bool, accumulate: Bool]` generate specialized Metal shaders at compile time with zero inner-loop branching!

---

## 3. Pattern 1: `2×2` Register-Blocked Tiled Matmul (`kernels/matmul.mojo`)

Matrix multiplication dominates 90%+ of Transformer FLOPs (`QKV`, `Q @ K^T`, `probs @ V`, `MLP`, `LM head`).

### Why Naive Matmul Fails
If every thread computed $C[r, c] = \sum_{k=0}^{K-1} A[r, k] B[k, c]$ directly from global memory, each element of $A$ and $B$ would be fetched from slow DRAM $N$ and $M$ times respectively — leaving the GPU arithmetic units starved waiting on memory!

### How `src/nanogpt/kernels/matmul.mojo` Solves It
Our `_matmul_kernel` assigns each `(16, 16, 1)` threadgroup (`256` threads) a `32 × 32` output tile (`BM=32, BN=32, BK=16`):

```text
           BN = 32 cols of B
         +--------+--------+
  BK=16  | tile_b [16, 32] |   <-- Shared by all 256 threads
         +--------+--------+
            |        |
            v        v
BM=32  +--------+ +--------+
rows   |tile_a  | | 2x2    |   <-- Each thread (tx, ty) keeps 4 accumulators:
of A   |[32, 16]| | outputs|       acc00, acc01, acc10, acc11 in registers!
       +--------+ +--------+
```

Walk through one `K`-tile loop (`k_start = 0, 16, 32, ...`):
1. **Cooperative Load + Zero-Padding:** All 256 threads team up cleanly: each thread `(tx, ty)` loads 2 elements of `A` into `tile_a[32, 16]` and 2 elements of `B` into `tile_b[16, 32]` (~4 KB total shared memory). Out-of-bounds indices (e.g. `V = 65` not divisible by `32`) write `0.0` so the math loop has **zero branches**.
2. **`barrier()`:** Every thread waits here until all 256 threads finish filling `tile_a` and `tile_b`.
3. **`2×2` Register Reuse:** Each thread loads 2 scalars from `tile_a` (`a0, a1`) and 2 scalars from `tile_b` (`b0, b1`) per `k in 0..16`, updating 4 registers (`acc00 += a0*b0`, `acc01 += a0*b1`, `acc10 += a1*b0`, `acc11 += a1*b1`) — **4 multiply-adds per 4 shared-memory reads**!
4. **`barrier()`** before loading the next `BK=16` chunk so no thread overwrites shared memory too early.

One generic kernel compiles cleanly into all three forms you see across backward passes:
- `matmul_nn`: $C = A B$
- `matmul_nt`: $C = A B^\top$
- `matmul_tn(..., accumulate=True)`: $C \mathrel{+}= A^\top B$ (for weight gradient accumulation without overwriting!)

---

## 4. Pattern 2: Shared-Memory Tree Reduction (`layernorm.mojo`, `attention.mojo`, `loss.mojo`)

Unlike elementwise ops (each element independent), **LayerNorm**, **Causal Softmax**, and **Cross-Entropy** must summarize an entire row (`mean`, `var`, `max`, `sum_exp`) before normalizing any element in that row.

Assigning one thread per row wastes 99% of the GPU's parallelism! Instead, we assign **one entire threadgroup (`LN_BLOCK = 128` threads) to each row `block_idx.x`**:

1. **Grid-Stride Accumulation:** Thread `tid` (`0..127`) walks columns `c = tid, tid + 128, tid + 256, ...` keeping a running local sum/max in registers, then writes 1 value to `sdata[tid]`.
2. **Binary Tree Reduction (`barrier()`):**
   - `stride = 64`: threads `0..63` add `sdata[tid + 64]` $\to$ `barrier()`
   - `stride = 32`: threads `0..31` add `sdata[tid + 32]` $\to$ `barrier()`
   - ... down to `stride = 1`!
   - Wait: in $\log_2(128) = 7$ steps, `sdata[0]` holds the exact row total/max, visible to all 128 threads!
3. **Parallel Writeback:** Every thread reads `sdata[0]` and writes its strided columns back in parallel.

---

## 5. Pattern 3: Race-Free Ownership (`embedding.mojo`)

Suppose batch sequence 0 contains token `5` at positions `t=1` and `t=3`. During `embedding_bwd`, both positions want to execute:
```text
dwte[5, c] += dout[0, 1, c]
dwte[5, c] += dout[0, 3, c]
```
If we launched one GPU thread per `(b, t, c)`, two threads would try to read-modify-write `dwte[5, c]` at the same moment — **a data race** that drops gradients!

### How `src/nanogpt/kernels/embedding.mojo` Avoids Atomics
Instead of slow floating-point atomics (`atomicAdd` can also introduce non-deterministic rounding order!), `_embedding_bwd_kernel` flips the parallelization axis:
- Launch **one thread per channel `c`** (`0 <= c < C`).
- Each thread owns column `c` exclusively and loops sequentially over `bt = 0 .. B*T - 1`, accumulating into `dwte[tok, c]` and `dwpe[t, c]`.

Because no two threads ever write to the same column `c`, the gradient accumulation is **100% lock-free, race-free, and bitwise deterministic across runs**. *(The same column-owner pattern is used in `add_bias_bwd` and `_mamba_embed_bwd_kernel`!)*

---

## Check Your Understanding
1. **Q:** Why does `_matmul_kernel` pad out-of-bounds loads in shared memory with `0.0` instead of checking `if row < M and col < N:` inside the inner `for k in range(16)` loop?  
   *A:* Branching `16` times inside the innermost arithmetic loop stalls SIMD GPU execution, whereas `a * 0.0 == 0.0` keeps every thread in lockstep!
2. **Q:** What happens if you forget a `barrier()` between loading `tile_a` and computing `acc00`?  
   *A:* Fast threads will read uninitialized garbage from `tile_a` before neighbor threads finish writing it from global memory.

**Next Lesson:** [03 — Calculus & Backpropagation by Hand](03-forward-backward.md) → derive every forward & backward formula that runs inside these Metal kernels!
