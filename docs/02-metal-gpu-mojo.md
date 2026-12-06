# 02 — Metal GPU Programming in Mojo

Mojo's `max.gpu` package compiles standard Mojo `def` functions directly to Apple Intermediate Representation (AIR) and `.metallib` shaders via Xcode's `metal` compiler, executing them on Apple Silicon's integrated GPU.

## 1. Host ↔ Device Lifecycle (`tensor.mojo`)

- **`DeviceContext`**: Manages the Metal command queue / execution stream (`max.gpu.host.DeviceContext`).
- **`DeviceBuffer[DType.float32]`**: GPU-resident memory managed by `GpuTensor` ([tensor.mojo](../src/nanogpt/tensor.mojo)).
- **`enqueue_function[kernel](...)`**: Asynchronously dispatches a Mojo kernel with `grid_dim` (number of threadgroups) and `block_dim` (threads per threadgroup).
- **`Pointer[Float32, ...]`**: Kernel arguments pass `DeviceBuffer` directly as `Pointer[Float32, ImmutAnyOrigin]` (read-only) or `Pointer[Float32, MutAnyOrigin]` (read-write), indexed with `ptr[unsafe_offset=idx]`. Integer dimensions are passed as `Int32` (since platform-dependent `Int` is not `DevicePassable`).

## 2. Register-Blocked Tiled Matrix Multiplication (`kernels/matmul.mojo`)

Matrix multiplication is the dominant cost in Transformers (`c_attn`, `Q @ K^T`, `probs @ V`, `c_proj`, `mlp_fc`, `mlp_proj`, `lm_head`).

In [matmul.mojo](../src/nanogpt/kernels/matmul.mojo), all three transpose combinations (`NN`, `NT`, `TN`) share one compile-time-parameterized kernel `_matmul_kernel[trans_a, trans_b, accumulate]`:

```text
Grid:  (ceildiv(N, 32), ceildiv(M, 32), batch)
Block: (16, 16, 1)  -> 256 threads per threadgroup, 2x2 outputs per thread
```

1. **Threadgroup (Shared) Memory**: Each threadgroup allocates `tile_a[32, 16]` and `tile_b[16, 32]` (`4 KB` total) using `stack_allocation[..., address_space=AddressSpace.SHARED]()`.
2. **Cooperative Load + Zero-Padding**: Each thread loads 2 elements of `A` and 2 elements of `B` per `K`-tile (`BK = 16`). Out-of-bounds loads (e.g. `vocab_size=65`) are zero-padded so the inner loop needs no branches.
3. **2×2 Register Blocking & Barriers**: `barrier()` ensures all 256 threads finish loading before each thread accumulates its 4 register outputs (`acc00`, `acc01`, `acc10`, `acc11`), halving barrier overhead and global memory traffic compared to `16×16` tiling.

## 3. Row-Wise Reductions (`layernorm.mojo`, `attention.mojo`, `loss.mojo`)

LayerNorm, Causal Softmax, and Cross-Entropy operate independently on each row (a token or attention query position). Each row is assigned one **threadgroup** of 128 threads:
- Threads stride across columns (`c = tid, tid + 128, ...`) to compute local partial sums/maxes.
- A tree reduction in shared memory (`stride = 64, 32, 16, 8, 4, 2, 1` with `barrier()`) produces the row's `mean`, `variance`, `max`, or `sum_exp`.
- All 128 threads then normalize/write the row in parallel.

## 4. Race-Free Embedding Backward (`kernels/embedding.mojo`)

In `embedding_bwd`, multiple `(b, t)` positions in a batch often share the same token ID `tok`. Parallelizing over `(b, t)` would create write races on `dwte[tok, c]`.

Instead, `_embedding_bwd_kernel` assigns **one thread per embedding channel `c`** (`0 <= c < C`) and loops sequentially over `bt in 0..(B * T)`. Every channel `c` is owned by a single thread, making accumulation into `dwte[tok, c]` and `dwpe[t, c]` completely race-free and deterministic without atomics.
