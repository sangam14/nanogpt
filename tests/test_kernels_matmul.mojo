from max.gpu.host import DeviceContext
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.matmul import matmul_nn, matmul_nt, matmul_tn


def _make_data(n: Int, offset: Float32) -> List[Float32]:
    var out_list = List[Float32](capacity=n)
    for i in range(n):
        out_list.append(Float32((i % 13) - 6) * 0.1 + offset)
    return out_list^


def _cpu_matmul(
    a: List[Float32],
    b: List[Float32],
    batch: Int,
    M: Int,
    N: Int,
    K: Int,
    trans_a: Bool,
    trans_b: Bool,
) -> List[Float32]:
    var out_list = List[Float32](capacity=batch * M * N)
    for _ in range(batch * M * N):
        out_list.append(0.0)
    for ba in range(batch):
        var a_base = ba * M * K
        var b_base = ba * K * N
        var c_base = ba * M * N
        for m in range(M):
            for n in range(N):
                var acc: Float32 = 0.0
                for k in range(K):
                    var av = a[a_base + k * M + m] if trans_a else a[a_base + m * K + k]
                    var bv = b[b_base + n * K + k] if trans_b else b[b_base + k * N + n]
                    acc += av * bv
                out_list[c_base + m * N + n] = acc
    return out_list^


def _assert_close(gpu: List[Float32], cpu: List[Float32], label: String) raises:
    if len(gpu) != len(cpu):
        raise Error(label + ": length mismatch")
    for i in range(len(gpu)):
        var diff = gpu[i] - cpu[i]
        if diff < 0.0:
            diff = -diff
        if diff >= 1e-4:
            raise Error(
                label
                + ": mismatch at "
                + String(i)
                + " gpu="
                + String(gpu[i])
                + " cpu="
                + String(cpu[i])
            )


def _check_case(ctx: DeviceContext, batch: Int, M: Int, N: Int, K: Int) raises:
    var a_host = _make_data(batch * M * K, 0.05)
    var b_nn_host = _make_data(batch * K * N, -0.03)
    var b_nt_host = _make_data(batch * N * K, 0.02)
    var a_tn_host = _make_data(batch * K * M, -0.01)

    var a_dev = GpuTensor.from_host(ctx, a_host, batch * M, K)
    var b_nn_dev = GpuTensor.from_host(ctx, b_nn_host, batch * K, N)
    var b_nt_dev = GpuTensor.from_host(ctx, b_nt_host, batch * N, K)
    var a_tn_dev = GpuTensor.from_host(ctx, a_tn_host, batch * K, M)
    var c_dev = GpuTensor.zeros(ctx, batch * M, N)

    # 1. NN: C = A @ B
    matmul_nn(ctx, a_dev, b_nn_dev, c_dev, M, N, K, batch)
    var cpu_nn = _cpu_matmul(a_host, b_nn_host, batch, M, N, K, False, False)
    _assert_close(c_dev.to_host(ctx), cpu_nn, "matmul_nn")

    # 2. NT: C = A @ B^T
    matmul_nt(ctx, a_dev, b_nt_dev, c_dev, M, N, K, batch)
    var cpu_nt = _cpu_matmul(a_host, b_nt_host, batch, M, N, K, False, True)
    _assert_close(c_dev.to_host(ctx), cpu_nt, "matmul_nt")

    # 3. TN (accumulate=False): C = A^T @ B
    matmul_tn(ctx, a_tn_dev, b_nn_dev, c_dev, M, N, K, batch, False)
    var cpu_tn = _cpu_matmul(a_tn_host, b_nn_host, batch, M, N, K, True, False)
    _assert_close(c_dev.to_host(ctx), cpu_tn, "matmul_tn")

    # 4. TN (accumulate=True): C += A^T @ B
    matmul_tn(ctx, a_tn_dev, b_nn_dev, c_dev, M, N, K, batch, True)
    var cpu_tn2 = List[Float32](capacity=len(cpu_tn))
    for i in range(len(cpu_tn)):
        cpu_tn2.append(cpu_tn[i] * 2.0)
    _assert_close(c_dev.to_host(ctx), cpu_tn2, "matmul_tn_accum")


def main() raises:
    var ctx = DeviceContext()
    _check_case(ctx, 1, 16, 16, 16)
    _check_case(ctx, 1, 17, 19, 35)
    _check_case(ctx, 4, 13, 11, 21)
    print("test_kernels_matmul PASSED!")
