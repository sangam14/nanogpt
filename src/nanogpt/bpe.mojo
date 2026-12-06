"""Pure-Mojo Byte-Pair Encoding (BPE) trainer, encoder, and decoder (Sennrich et al. 2015)."""

from std.collections import Dict


def _pair_key(a: Int32, b: Int32) -> UInt64:
    return (UInt64(UInt32(a)) << 32) | UInt64(UInt32(b))


def _merge_pair(
    ids: List[Int32], p0: Int32, p1: Int32, new_id: Int32
) -> List[Int32]:
    var out_ids = List[Int32](capacity=len(ids))
    var i = 0
    var n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == p0 and ids[i + 1] == p1:
            out_ids.append(new_id)
            i += 2
        else:
            out_ids.append(ids[i])
            i += 1
    return out_ids^


struct BPETokenizer(Movable):
    """Byte-level BPE tokenizer trained and executed in pure Mojo."""

    var merges_a: List[Int32]
    var merges_b: List[Int32]
    var merges_id: List[Int32]
    var vocab: List[List[UInt8]]

    def __init__(
        out self,
        var merges_a: List[Int32],
        var merges_b: List[Int32],
        var merges_id: List[Int32],
        var vocab: List[List[UInt8]],
    ):
        self.merges_a = merges_a^
        self.merges_b = merges_b^
        self.merges_id = merges_id^
        self.vocab = vocab^

    def vocab_size(self) -> Int:
        return len(self.vocab)

    @staticmethod
    def train(text: String, vocab_size: Int) raises -> BPETokenizer:
        """Train byte-level BPE merges on `text` up to `vocab_size` (>= 256)."""
        if vocab_size < 256:
            raise Error("BPETokenizer.train: vocab_size must be >= 256")
        var raw = text.as_bytes()
        var ids = List[Int32](capacity=len(raw))
        for i in range(len(raw)):
            ids.append(Int32(raw[i]))

        var vocab = List[List[UInt8]](capacity=vocab_size)
        for b in range(256):
            var bs = List[UInt8]()
            bs.append(UInt8(b))
            vocab.append(bs^)

        var merges_a = List[Int32]()
        var merges_b = List[Int32]()
        var merges_id = List[Int32]()

        var num_merges = vocab_size - 256
        for m in range(num_merges):
            if len(ids) < 2:
                break
            var counts = Dict[UInt64, Int]()
            var best_cnt = 0
            var best_a: Int32 = 0
            var best_b: Int32 = 0

            for i in range(len(ids) - 1):
                var a = ids[i]
                var b = ids[i + 1]
                var k = _pair_key(a, b)
                var c = 1
                if k in counts:
                    c = counts[k] + 1
                counts[k] = c
                if c > best_cnt:
                    best_cnt = c
                    best_a = a
                    best_b = b

            if best_cnt < 2:
                break

            var new_id = Int32(256 + m)
            ids = _merge_pair(ids, best_a, best_b, new_id)
            merges_a.append(best_a)
            merges_b.append(best_b)
            merges_id.append(new_id)

            var merged_bytes = List[UInt8]()
            var va = vocab[Int(best_a)].copy()
            var vb = vocab[Int(best_b)].copy()
            for j in range(len(va)):
                merged_bytes.append(va[j])
            for j in range(len(vb)):
                merged_bytes.append(vb[j])
            vocab.append(merged_bytes^)

        return BPETokenizer(merges_a^, merges_b^, merges_id^, vocab^)

    def encode(self, text: String) -> List[Int32]:
        """Encode `text` into BPE token IDs by applying learned merges in rank order."""
        var raw = text.as_bytes()
        var ids = List[Int32](capacity=len(raw))
        for i in range(len(raw)):
            ids.append(Int32(raw[i]))
        for m in range(len(self.merges_a)):
            if len(ids) < 2:
                break
            ids = _merge_pair(ids, self.merges_a[m], self.merges_b[m], self.merges_id[m])
        return ids^

    def decode(self, ids: List[Int32]) raises -> String:
        """Decode BPE token IDs back into a UTF-8 string."""
        var raw = List[UInt8]()
        var v = len(self.vocab)
        for i in range(len(ids)):
            var id_val = Int(ids[i])
            if id_val < 0 or id_val >= v:
                raise Error("BPETokenizer.decode: token ID out of range: " + String(id_val))
            var bs = self.vocab[id_val].copy()
            for j in range(len(bs)):
                raw.append(bs[j])
        return String(unsafe_from_utf8=raw)

    def save(self, path: String) raises:
        """Save BPE merge table to `path`."""
        var out_str = String(len(self.merges_a)) + "\n"
        for i in range(len(self.merges_a)):
            out_str += (
                String(self.merges_a[i])
                + " "
                + String(self.merges_b[i])
                + " "
                + String(self.merges_id[i])
                + "\n"
            )
        with open(path, "w") as f:
            f.write(out_str)

    @staticmethod
    def load(path: String) raises -> BPETokenizer:
        """Load BPE merge table from `path`."""
        var content: String
        with open(path, "r") as f:
            content = f.read()
        var lines = content.split("\n")
        if len(lines) == 0:
            raise Error("BPETokenizer.load: empty file " + path)
        var n_merges = atol(String(lines[0]))

        var vocab = List[List[UInt8]](capacity=256 + n_merges)
        for b in range(256):
            var bs = List[UInt8]()
            bs.append(UInt8(b))
            vocab.append(bs^)

        var merges_a = List[Int32](capacity=n_merges)
        var merges_b = List[Int32](capacity=n_merges)
        var merges_id = List[Int32](capacity=n_merges)

        for i in range(1, n_merges + 1):
            var parts = String(lines[i]).split(" ")
            var a = Int32(atol(String(parts[0])))
            var b = Int32(atol(String(parts[1])))
            var nid = Int32(atol(String(parts[2])))
            merges_a.append(a)
            merges_b.append(b)
            merges_id.append(nid)

            var merged_bytes = List[UInt8]()
            var va = vocab[Int(a)].copy()
            var vb = vocab[Int(b)].copy()
            for j in range(len(va)):
                merged_bytes.append(va[j])
            for j in range(len(vb)):
                merged_bytes.append(vb[j])
            vocab.append(merged_bytes^)

        return BPETokenizer(merges_a^, merges_b^, merges_id^, vocab^)
