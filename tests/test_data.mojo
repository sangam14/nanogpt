from nanogpt.data import Dataset, CharTokenizer


def _write_test_bin(path: String, count: Int) raises:
    var raw = List[UInt8](capacity=count * 2)
    for i in range(count):
        var lo = UInt8(i & 0xFF)
        var hi = UInt8((i >> 8) & 0xFF)
        raw.append(lo)
        raw.append(hi)
    with open(path, "w") as f:
        f.write_bytes(raw)


def _write_test_meta(path: String) raises:
    var content = '{"vocab_size": 5, "itos": ["h", "e", "l", "o", "!"]}'
    with open(path, "w") as f:
        f.write(content)


def test_dataset_get_batch() raises:
    var bin_path = "/tmp/nanogpt_test_data.bin"
    _write_test_bin(bin_path, 100)

    var ds = Dataset.load(bin_path)
    if ds.num_tokens() != 100:
        raise Error("Expected 100 tokens, got " + String(ds.num_tokens()))

    var seed: UInt64 = 42
    var batch = ds.get_batch(2, 8, seed)
    var x = batch[0].copy()
    var y = batch[1].copy()
    if len(x) != 16 or len(y) != 16:
        raise Error("Expected batch length 16")
    for i in range(16):
        if y[i] != x[i] + 1:
            raise Error("Expected y[i] == x[i] + 1 at " + String(i))


def test_dataset_too_short() raises:
    var bin_path = "/tmp/nanogpt_test_short.bin"
    _write_test_bin(bin_path, 8)
    var ds = Dataset.load(bin_path)
    var raised = False
    try:
        var seed: UInt64 = 1
        var _ = ds.get_batch(1, 8, seed)
    except:
        raised = True
    if not raised:
        raise Error("Expected error when num_tokens <= block_size")


def test_char_tokenizer_roundtrip() raises:
    var meta_path = "/tmp/nanogpt_test_meta.json"
    _write_test_meta(meta_path)
    var tok = CharTokenizer.load(meta_path)
    if tok.vocab_size() != 5:
        raise Error("Expected vocab_size 5, got " + String(tok.vocab_size()))
    var ids = tok.encode("hello!")
    if len(ids) != 6:
        raise Error("Expected 6 token ids")
    var decoded = tok.decode(ids)
    if decoded != "hello!":
        raise Error("Roundtrip mismatch: got '" + decoded + "'")


def main() raises:
    test_dataset_get_batch()
    test_dataset_too_short()
    test_char_tokenizer_roundtrip()
    print("test_data PASSED!")
