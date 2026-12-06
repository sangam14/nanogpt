from max.gpu.host import DeviceBuffer, DeviceContext
from nanogpt.tensor import GpuTensor
from nanogpt.data import PackedDataset, PrefetchLoader
from nanogpt.bpe import BPETokenizer
from nanogpt.kernels.attention import doc_causal_softmax_fwd, doc_causal_softmax_bwd


def _to_int32_dev(ctx: DeviceContext, vals: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var h = ctx.enqueue_create_host_buffer[DType.int32](len(vals))
    for i in range(len(vals)):
        h[i] = vals[i]
    var d = ctx.enqueue_create_buffer[DType.int32](len(vals))
    ctx.enqueue_copy(d, h)
    ctx.synchronize()
    return d^


def test_packed_dataset_and_prefetch() raises:
    # Documents separated by eot=99: [1, 2, 99, 3, 4, 5, 99, 6, 7]
    var toks = List[Int32]()
    toks.append(1); toks.append(2); toks.append(99)
    toks.append(3); toks.append(4); toks.append(5); toks.append(99)
    toks.append(6); toks.append(7)
    var pds = PackedDataset(toks^, eot_token=99)
    var batch = pds.get_packed_batch(batch_size=1, block_size=6, start_idx=0)
    var x = batch[0].copy()
    var y = batch[1].copy()
    var doc_ids = batch[2].copy()
    if len(x) != 6 or len(y) != 6 or len(doc_ids) != 6:
        raise Error("Unexpected packed batch lengths")
    # doc_ids should be [0, 0, 0, 1, 1, 1]
    if doc_ids[0] != 0 or doc_ids[2] != 0 or doc_ids[3] != 1 or doc_ids[5] != 1:
        raise Error("Unexpected doc_ids boundaries")

    var loader = PrefetchLoader(pds^, batch_size=1, block_size=4)
    var b1 = loader.next_batch()
    var b2 = loader.next_batch()
    if len(b1[0]) != 4 or len(b2[0]) != 4:
        raise Error("PrefetchLoader batch size mismatch")


def test_doc_causal_softmax(ctx: DeviceContext) raises:
    comptime B = 1
    comptime H = 1
    comptime T = 4
    var scores_h = List[Float32]()
    var dprobs_h = List[Float32]()
    for i in range(T * T):
        scores_h.append(Float32(1.0))
        dprobs_h.append(Float32(i + 1) * 0.1)
    # Row 0,1 in doc 0; row 2,3 in doc 1 -> row 2 must NOT attend to cols 0,1!
    var doc_ids_h = List[Int32]()
    doc_ids_h.append(0); doc_ids_h.append(0); doc_ids_h.append(1); doc_ids_h.append(1)
    var doc_ids_dev = _to_int32_dev(ctx, doc_ids_h)

    var scores_d = GpuTensor.from_host(ctx, scores_h, B, H, T, T)
    var probs_d = GpuTensor.zeros(ctx, B, H, T, T)
    var dprobs_d = GpuTensor.from_host(ctx, dprobs_h, B, H, T, T)
    var dscores_d = GpuTensor.zeros(ctx, B, H, T, T)

    doc_causal_softmax_fwd(ctx, scores_d, probs_d, doc_ids_dev, B, H, T, 1.0)
    doc_causal_softmax_bwd(ctx, dprobs_d, probs_d, dscores_d, doc_ids_dev, B, H, T, 1.0)

    var p = probs_d.to_host(ctx)
    var ds = dscores_d.to_host(ctx)
    # Row 2 (doc 1): cols 0, 1 must be 0.0; col 2 must be 1.0
    if p[2 * T + 0] != 0.0 or p[2 * T + 1] != 0.0 or p[2 * T + 2] != 1.0:
        raise Error("doc_causal_softmax_fwd leaked across documents")
    if ds[2 * T + 0] != 0.0 or ds[2 * T + 1] != 0.0:
        raise Error("doc_causal_softmax_bwd leaked across documents")
    # Row 3 (doc 1): cols 2, 3 should each be 0.5
    if p[3 * T + 2] < 0.499 or p[3 * T + 3] < 0.499:
        raise Error("doc_causal_softmax_fwd within-doc weights wrong")


def test_bpe_train_encode_decode_save_load() raises:
    var corpus = String("aaabdaaabac aaabdaaabac aaabdaaabac")
    var tok = BPETokenizer.train(corpus, vocab_size=260)
    if tok.vocab_size() != 260:
        raise Error("Expected vocab_size 260, got " + String(tok.vocab_size()))
    var ids = tok.encode("aaabdaaabac")
    # Compression: 11 bytes should compress to fewer tokens (e.g. 5 or 6)
    if len(ids) >= 11:
        raise Error("Expected BPE compression, got len=" + String(len(ids)))
    var dec = tok.decode(ids)
    if dec != "aaabdaaabac":
        raise Error("BPE decode mismatch: " + dec)

    var bpe_path = "/tmp/test_bpe.model"
    tok.save(bpe_path)
    var loaded = BPETokenizer.load(bpe_path)
    var ids2 = loaded.encode("aaabdaaabac")
    if len(ids2) != len(ids):
        raise Error("Loaded BPE encode length mismatch")
    for i in range(len(ids)):
        if ids2[i] != ids[i]:
            raise Error("Loaded BPE encode mismatch at " + String(i))


def main() raises:
    var ctx = DeviceContext()
    test_packed_dataset_and_prefetch()
    test_doc_causal_softmax(ctx)
    test_bpe_train_encode_decode_save_load()
    print("test_dataloader_bpe PASSED!")
