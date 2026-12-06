"""Binary dataset loader and character-level tokenizer for nanoGPT."""

from std.collections import Dict


def _xorshift64(mut state: UInt64) -> UInt64:
    """Fast deterministic 64-bit PRNG for batch sampling."""
    if state == 0:
        state = 88172645463325252
    state ^= state << 13
    state ^= state >> 7
    state ^= state << 17
    return state


struct Dataset(Movable):
    """In-memory view of a little-endian uint16 token binary file (train.bin / val.bin)."""

    var tokens: List[Int32]

    def __init__(out self, var tokens: List[Int32]):
        self.tokens = tokens^

    @staticmethod
    def load(path: String) raises -> Dataset:
        """Load little-endian uint16 token IDs from `path` into `List[Int32]`."""
        var raw: List[UInt8]
        with open(path, "r") as f:
            raw = f.read_bytes()
        if len(raw) % 2 != 0:
            raise Error("Dataset.load: expected even byte count for uint16 tokens in " + path)
        var n = len(raw) // 2
        var tokens = List[Int32](capacity=n)
        for i in range(n):
            var lo = Int32(raw[2 * i])
            var hi = Int32(raw[2 * i + 1])
            tokens.append(lo | (hi << 8))
        return Dataset(tokens^)

    def num_tokens(self) -> Int:
        """Return total number of tokens in the dataset."""
        return len(self.tokens)

    def get_batch(
        self, batch_size: Int, block_size: Int, mut rng_state: UInt64
    ) raises -> Tuple[List[Int32], List[Int32]]:
        """Sample `batch_size` random `(x, y)` sequences of length `block_size`.

        Returns flattened `(x, y)` of length `batch_size * block_size` where
        `y[b, t] = tokens[start_b + t + 1]` is the next-token target for `x[b, t]`.
        """
        var n = len(self.tokens)
        if n <= block_size:
            raise Error(
                "Dataset.get_batch: dataset length ("
                + String(n)
                + ") must exceed block_size ("
                + String(block_size)
                + ")"
            )
        var max_start = n - block_size
        var total = batch_size * block_size
        var x = List[Int32](capacity=total)
        var y = List[Int32](capacity=total)

        for _ in range(batch_size):
            var r = _xorshift64(rng_state)
            var start = Int(r % UInt64(max_start))
            for t in range(block_size):
                x.append(self.tokens[start + t])
                y.append(self.tokens[start + t + 1])

        return (x^, y^)


struct PackedDataset(Movable):
    """Sequence-packed token dataset with document boundary IDs (`doc_ids`).

    Packs multiple documents separated by `eot_token` contiguously into
    `block_size` chunks with zero padding waste, recording a per-token
    `doc_id` so attention can mask cross-document tokens.
    """

    var tokens: List[Int32]
    var doc_ids: List[Int32]

    def __init__(out self, var tokens: List[Int32], eot_token: Int32):
        var n = len(tokens)
        var d_ids = List[Int32](capacity=n)
        var cur_doc: Int32 = 0
        for i in range(n):
            d_ids.append(cur_doc)
            if tokens[i] == eot_token:
                cur_doc += 1
        self.tokens = tokens^
        self.doc_ids = d_ids^

    @staticmethod
    def load(path: String, eot_token: Int32) raises -> PackedDataset:
        var ds = Dataset.load(path)
        return PackedDataset(ds.tokens.copy(), eot_token)

    def get_packed_batch(
        self, batch_size: Int, block_size: Int, start_idx: Int
    ) raises -> Tuple[List[Int32], List[Int32], List[Int32]]:
        """Return `(x, y, doc_ids)` of shape `[batch_size * block_size]`."""
        var n = len(self.tokens)
        if n <= block_size:
            raise Error("PackedDataset: dataset shorter than block_size")
        var total = batch_size * block_size
        var x = List[Int32](capacity=total)
        var y = List[Int32](capacity=total)
        var d = List[Int32](capacity=total)
        var max_start = n - block_size
        for b in range(batch_size):
            var s = (start_idx + b * block_size) % max_start
            for t in range(block_size):
                x.append(self.tokens[s + t])
                y.append(self.tokens[s + t + 1])
                d.append(self.doc_ids[s + t])
        return (x^, y^, d^)


struct PrefetchLoader(Movable):
    """Double-buffered producer-consumer dataloader prefetching the next batch."""

    var dataset: PackedDataset
    var batch_size: Int
    var block_size: Int
    var cursor: Int
    var buf_x: List[List[Int32]]
    var buf_y: List[List[Int32]]
    var buf_d: List[List[Int32]]
    var read_slot: Int

    def __init__(
        out self, var dataset: PackedDataset, batch_size: Int, block_size: Int
    ) raises:
        self.dataset = dataset^
        self.batch_size = batch_size
        self.block_size = block_size
        self.cursor = 0
        self.buf_x = List[List[Int32]]()
        self.buf_y = List[List[Int32]]()
        self.buf_d = List[List[Int32]]()
        self.read_slot = 0
        # Pre-fill both ring slots
        for _ in range(2):
            var b = self.dataset.get_packed_batch(batch_size, block_size, self.cursor)
            self.buf_x.append(b[0].copy())
            self.buf_y.append(b[1].copy())
            self.buf_d.append(b[2].copy())
            self.cursor += batch_size * block_size

    def next_batch(mut self) raises -> Tuple[List[Int32], List[Int32], List[Int32]]:
        """Consume current prefetched slot and refill it for the next step."""
        var slot = self.read_slot
        var out_x = self.buf_x[slot].copy()
        var out_y = self.buf_y[slot].copy()
        var out_d = self.buf_d[slot].copy()

        var next_b = self.dataset.get_packed_batch(
            self.batch_size, self.block_size, self.cursor
        )
        self.buf_x[slot] = next_b[0].copy()
        self.buf_y[slot] = next_b[1].copy()
        self.buf_d[slot] = next_b[2].copy()
        self.cursor += self.batch_size * self.block_size
        self.read_slot = 1 - slot
        return (out_x^, out_y^, out_d^)


struct CharTokenizer(Movable):
    """Character-level tokenizer backed by `meta.json` (`itos` array)."""

    var itos: List[String]
    var stoi: Dict[String, Int32]

    def __init__(out self, var itos: List[String], var stoi: Dict[String, Int32]):
        self.itos = itos^
        self.stoi = stoi^

    @staticmethod
    def load(meta_path: String) raises -> CharTokenizer:
        """Parse `"itos": [...]` from `meta.json` produced by `prepare.py`."""
        var content: String
        with open(meta_path, "r") as f:
            content = f.read()

        var key_idx = content.find('"itos"')
        if key_idx == -1:
            raise Error("CharTokenizer.load: missing 'itos' key in " + meta_path)

        var arr_start = content.find("[", key_idx)
        if arr_start == -1:
            raise Error("CharTokenizer.load: malformed 'itos' array in " + meta_path)

        var itos = List[String]()
        var stoi = Dict[String, Int32]()
        var i = arr_start + 1
        var n = content.byte_length()
        var bytes = content.as_bytes()

        while i < n:
            var b = bytes[i]
            if b == UInt8(ord("]")):
                break
            if b == UInt8(ord('"')):
                i += 1
                var ch_bytes = List[UInt8]()
                while i < n:
                    var c = bytes[i]
                    if c == UInt8(ord('"')):
                        break
                    if c == UInt8(ord("\\")) and i + 1 < n:
                        i += 1
                        var esc = bytes[i]
                        if esc == UInt8(ord("n")):
                            ch_bytes.append(UInt8(ord("\n")))
                        elif esc == UInt8(ord("r")):
                            ch_bytes.append(UInt8(ord("\r")))
                        elif esc == UInt8(ord("t")):
                            ch_bytes.append(UInt8(ord("\t")))
                        elif esc == UInt8(ord('"')):
                            ch_bytes.append(UInt8(ord('"')))
                        elif esc == UInt8(ord("\\")):
                            ch_bytes.append(UInt8(ord("\\")))
                        else:
                            ch_bytes.append(esc)
                    else:
                        ch_bytes.append(c)
                    i += 1
                var s = String(unsafe_from_utf8=ch_bytes)
                var idx = Int32(len(itos))
                stoi[s] = idx
                itos.append(s)
            i += 1

        if len(itos) == 0:
            raise Error("CharTokenizer.load: empty 'itos' in " + meta_path)
        return CharTokenizer(itos^, stoi^)

    def vocab_size(self) -> Int:
        return len(self.itos)

    def encode(self, text: String) raises -> List[Int32]:
        """Encode UTF-8 string character-by-character into token IDs."""
        var out_ids = List[Int32]()
        for ch in text.codepoint_slices():
            var s = String(ch)
            if s not in self.stoi:
                raise Error("CharTokenizer.encode: unknown character '" + s + "'")
            out_ids.append(self.stoi[s])
        return out_ids^

    def decode(self, ids: List[Int32]) raises -> String:
        """Decode token IDs back into a string."""
        var out_str = String("")
        var v = len(self.itos)
        for i in range(len(ids)):
            var id_val = Int(ids[i])
            if id_val < 0 or id_val >= v:
                raise Error("CharTokenizer.decode: token ID out of range: " + String(id_val))
            out_str += self.itos[id_val]
        return out_str


struct ImageDataset(Movable):
    """In-memory uint8 RGB image dataset + uint8 class labels (e.g. CIFAR-10)."""

    var images: List[UInt8]
    var labels: List[Int32]
    var img_size: Int
    var in_chans: Int
    var img_bytes: Int

    def __init__(
        out self,
        var images: List[UInt8],
        var labels: List[Int32],
        img_size: Int,
        in_chans: Int,
    ):
        self.images = images^
        self.labels = labels^
        self.img_size = img_size
        self.in_chans = in_chans
        self.img_bytes = img_size * img_size * in_chans

    @staticmethod
    def load(
        images_path: String, labels_path: String, img_size: Int, in_chans: Int
    ) raises -> ImageDataset:
        var raw_imgs: List[UInt8]
        with open(images_path, "r") as f:
            raw_imgs = f.read_bytes()
        var raw_lbls: List[UInt8]
        with open(labels_path, "r") as f:
            raw_lbls = f.read_bytes()

        var img_bytes = img_size * img_size * in_chans
        if len(raw_imgs) != len(raw_lbls) * img_bytes:
            raise Error("ImageDataset.load: image/label byte count mismatch")

        var labels = List[Int32](capacity=len(raw_lbls))
        for i in range(len(raw_lbls)):
            labels.append(Int32(raw_lbls[i]))
        return ImageDataset(raw_imgs^, labels^, img_size, in_chans)

    def num_images(self) -> Int:
        return len(self.labels)

    def get_batch(
        self, batch_size: Int, mut rng_state: UInt64
    ) raises -> Tuple[List[Float32], List[Int32]]:
        """Sample `batch_size` random images normalized to `[-1, 1]` and labels."""
        var n = len(self.labels)
        if n == 0:
            raise Error("ImageDataset.get_batch: empty dataset")
        var x = List[Float32](capacity=batch_size * self.img_bytes)
        var y = List[Int32](capacity=batch_size)
        for _ in range(batch_size):
            var idx = Int(_xorshift64(rng_state) % UInt64(n))
            var base = idx * self.img_bytes
            for p in range(self.img_bytes):
                x.append(Float32(self.images[base + p]) / Float32(127.5) - Float32(1.0))
            y.append(self.labels[idx])
        return (x^, y^)



    def get_slice(
        self, start: Int, count: Int
    ) raises -> Tuple[List[Float32], List[Int32]]:
        """Return `count` consecutive images normalized to `[-1, 1]` from `start`."""
        var x = List[Float32](capacity=count * self.img_bytes)
        var y = List[Int32](capacity=count)
        for i in range(count):
            var idx = start + i
            var base = idx * self.img_bytes
            for p in range(self.img_bytes):
                x.append(Float32(self.images[base + p]) / Float32(127.5) - Float32(1.0))
            y.append(self.labels[idx])
        return (x^, y^)


