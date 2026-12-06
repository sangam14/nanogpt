from std.math import exp
from max.gpu.host import DeviceContext
from nanogpt.config import ViTConfig
from nanogpt.data import ImageDataset
from nanogpt.tensor import GpuTensor
from nanogpt.kernels.attention import softmax_fwd, softmax_bwd
from nanogpt.kernels.patch_embed import (
    patchify_fwd,
    patchify_bwd,
    cls_pos_add_fwd,
    cls_pos_add_bwd,
    cls_pool_fwd,
    cls_pool_bwd,
)


def test_vit_config_and_dataset() raises:
    var cfg = ViTConfig.cifar10_default()
    if cfg.num_patches() != 64 or cfg.seq_len() != 65 or cfg.patch_dim() != 48:
        raise Error("Unexpected ViTConfig cifar10_default geometry")

    # Write tiny 2-image (2x2x3) dataset to /tmp
    var imgs = List[UInt8]()
    for i in range(2 * 12):
        imgs.append(UInt8((i * 20) % 256))
    var labels = List[UInt8]()
    labels.append(3)
    labels.append(7)
    with open("/tmp/vit_test_imgs.bin", "w") as f:
        f.write_bytes(imgs)
    with open("/tmp/vit_test_lbls.bin", "w") as f:
        f.write_bytes(labels)

    var ds = ImageDataset.load("/tmp/vit_test_imgs.bin", "/tmp/vit_test_lbls.bin", 2, 3)
    if ds.num_images() != 2:
        raise Error("Expected 2 images")
    var rng: UInt64 = 42
    var batch = ds.get_batch(2, rng)
    if len(batch[0]) != 24 or len(batch[1]) != 2:
        raise Error("Unexpected ImageDataset batch sizes")


def _assert_close(gpu: List[Float32], cpu: List[Float32], label: String, tol: Float32 = 1e-4) raises:
    if len(gpu) != len(cpu):
        raise Error(label + ": length mismatch")
    for i in range(len(gpu)):
        var diff = gpu[i] - cpu[i]
        if diff < 0.0:
            diff = -diff
        if diff >= tol:
            raise Error(
                label
                + ": mismatch at "
                + String(i)
                + " gpu="
                + String(gpu[i])
                + " cpu="
                + String(cpu[i])
            )


def test_bidirectional_softmax(ctx: DeviceContext) raises:
    comptime B = 2
    comptime H = 2
    comptime S = 5
    var scale = Float32(0.5)
    var total = B * H * S * S
    var scores_h = List[Float32]()
    var dprobs_h = List[Float32]()
    for i in range(total):
        scores_h.append(Float32((i % 11) - 5) * 0.2)
        dprobs_h.append(Float32((i % 7) - 3) * 0.15)

    var scores_d = GpuTensor.from_host(ctx, scores_h, B, H, S, S)
    var probs_d = GpuTensor.zeros(ctx, B, H, S, S)
    var dprobs_d = GpuTensor.from_host(ctx, dprobs_h, B, H, S, S)
    var dscores_d = GpuTensor.zeros(ctx, B, H, S, S)

    softmax_fwd(ctx, scores_d, probs_d, B, H, S, scale)
    softmax_bwd(ctx, dprobs_d, probs_d, dscores_d, B, H, S, scale)

    var cpu_probs = List[Float32](capacity=total)
    var cpu_dscores = List[Float32](capacity=total)
    for _ in range(total):
        cpu_probs.append(0.0)
        cpu_dscores.append(0.0)

    for bh in range(B * H):
        for r in range(S):
            var base = (bh * S + r) * S
            var max_v = Float32(-1e30)
            for c in range(S):
                var v = scores_h[base + c] * scale
                if v > max_v:
                    max_v = v
            var s_exp = Float32(0.0)
            for c in range(S):
                var e = exp(scores_h[base + c] * scale - max_v)
                cpu_probs[base + c] = e
                s_exp += e
            var dot = Float32(0.0)
            for c in range(S):
                cpu_probs[base + c] /= s_exp
                dot += cpu_probs[base + c] * dprobs_h[base + c]
            for c in range(S):
                cpu_dscores[base + c] = cpu_probs[base + c] * (dprobs_h[base + c] - dot) * scale

    _assert_close(probs_d.to_host(ctx), cpu_probs, "softmax_fwd")
    _assert_close(dscores_d.to_host(ctx), cpu_dscores, "softmax_bwd")


def test_patch_embed_and_cls(ctx: DeviceContext) raises:
    # B=2, img=4x4x3, patch=2 -> N=4 patches, patch_dim=12, C=6, seq_len=5
    comptime B = 2
    comptime H_IMG = 4
    comptime P = 2
    comptime CH = 3
    comptime N = 4
    comptime PD = 12
    comptime C = 6
    comptime S = 5

    var imgs_h = List[Float32]()
    for i in range(B * H_IMG * H_IMG * CH):
        imgs_h.append(Float32(i) * 0.01)
    var imgs_d = GpuTensor.from_host(ctx, imgs_h, B, H_IMG, H_IMG, CH)
    var patches_d = GpuTensor.zeros(ctx, B * N, PD)
    patchify_fwd(ctx, imgs_d, patches_d, B, H_IMG, P, CH)
    var patches_h = patches_d.to_host(ctx)
    # Patch (0,0) pixel (1,1) channel 2 -> img[0, 1, 1, 2] = index (1*4 + 1)*3 + 2 = 17
    if patches_h[(0 * P + 1) * (P * CH) + 1 * CH + 2] != imgs_h[17]:
        raise Error("patchify_fwd indexing mismatch")

    var proj_h = List[Float32]()
    for i in range(B * N * C):
        proj_h.append(Float32(i + 1) * 0.1)
    var proj_d = GpuTensor.from_host(ctx, proj_h, B * N, C)
    var cls_h = List[Float32]()
    for c in range(C):
        cls_h.append(Float32(c + 10))
    var cls_d = GpuTensor.from_host(ctx, cls_h, 1, C)
    var pos_h = List[Float32]()
    for i in range(S * C):
        pos_h.append(Float32(i) * 0.05)
    var pos_d = GpuTensor.from_host(ctx, pos_h, S, C)
    var seq_d = GpuTensor.zeros(ctx, B * S, C)

    cls_pos_add_fwd(ctx, proj_d, cls_d, pos_d, seq_d, B, N, C)
    var pooled_d = GpuTensor.zeros(ctx, B, C)
    cls_pool_fwd(ctx, seq_d, pooled_d, B, S, C)
    var pooled_h = pooled_d.to_host(ctx)
    # Check batch 1 [CLS] = cls[c] + pos[0, c]
    for c in range(C):
        var expected = cls_h[c] + pos_h[c]
        if pooled_h[1 * C + c] != expected:
            raise Error("cls_pool_fwd mismatch")

    # Check cls_pos_add_bwd accumulates dcls and dpos across B
    var dseq_h = List[Float32]()
    for _ in range(B * S * C):
        dseq_h.append(1.0)
    var dseq_d = GpuTensor.from_host(ctx, dseq_h, B * S, C)
    var dproj_d = GpuTensor.zeros(ctx, B * N, C)
    var dcls_d = GpuTensor.zeros(ctx, 1, C)
    var dpos_d = GpuTensor.zeros(ctx, S, C)
    cls_pos_add_bwd(ctx, dseq_d, dproj_d, dcls_d, dpos_d, B, N, C)
    var dcls_h = dcls_d.to_host(ctx)
    var dpos_h = dpos_d.to_host(ctx)
    if dcls_h[0] != Float32(B) or dpos_h[0] != Float32(B):
        raise Error("cls_pos_add_bwd accumulation mismatch")


def main() raises:
    var ctx = DeviceContext()
    test_vit_config_and_dataset()
    test_bidirectional_softmax(ctx)
    test_patch_embed_and_cls(ctx)
    print("test_vit PASSED!")
