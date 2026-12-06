"""Binary NGPT checkpoint save/load for trained models and exported GPT-2 weights."""

from std.memory import bitcast
from max.gpu.host import DeviceContext
from nanogpt.config import GPTConfig
from nanogpt.tensor import GpuTensor
from nanogpt.model import GPT, GPTParameters, AdamWState


def _append_u32(mut buf: List[UInt8], val: UInt32):
    buf.append(UInt8(val & 0xFF))
    buf.append(UInt8((val >> 8) & 0xFF))
    buf.append(UInt8((val >> 16) & 0xFF))
    buf.append(UInt8((val >> 24) & 0xFF))


def _append_i32(mut buf: List[UInt8], val: Int32):
    _append_u32(buf, bitcast[DType.uint32](val))


def _append_f32(mut buf: List[UInt8], val: Float32):
    _append_u32(buf, bitcast[DType.uint32](val))


def _read_u32(buf: List[UInt8], offset: Int) -> UInt32:
    return (
        UInt32(buf[offset])
        | (UInt32(buf[offset + 1]) << 8)
        | (UInt32(buf[offset + 2]) << 16)
        | (UInt32(buf[offset + 3]) << 24)
    )


def _read_i32(buf: List[UInt8], offset: Int) -> Int32:
    return bitcast[DType.int32](_read_u32(buf, offset))


def _read_f32(buf: List[UInt8], offset: Int) -> Float32:
    return bitcast[DType.float32](_read_u32(buf, offset))


def _append_tensor(ctx: DeviceContext, mut buf: List[UInt8], t: GpuTensor) raises:
    var vals = t.to_host(ctx)
    for i in range(len(vals)):
        _append_f32(buf, vals[i])


def _read_tensor(
    ctx: DeviceContext,
    buf: List[UInt8],
    mut offset: Int,
    mut t: GpuTensor,
) raises:
    var n = t.numel()
    if offset + n * 4 > len(buf):
        raise Error("load_checkpoint: unexpected EOF while reading tensor")
    var vals = List[Float32](capacity=n)
    for _ in range(n):
        vals.append(_read_f32(buf, offset))
        offset += 4
    var tmp = GpuTensor.from_host(ctx, vals, t.d0, t.d1, t.d2, t.d3)
    ctx.enqueue_copy(t.device_buffer, tmp.device_buffer)
    ctx.synchronize()


def _append_params(ctx: DeviceContext, mut buf: List[UInt8], params: GPTParameters, cfg: GPTConfig) raises:
    _append_tensor(ctx, buf, params.wte)
    _append_tensor(ctx, buf, params.wpe)
    for l in range(cfg.n_layer):
        _append_tensor(ctx, buf, params.blocks[l].ln1_w)
        if cfg.bias:
            _append_tensor(ctx, buf, params.blocks[l].ln1_b)
        _append_tensor(ctx, buf, params.blocks[l].c_attn_w)
        if cfg.bias:
            _append_tensor(ctx, buf, params.blocks[l].c_attn_b)
        _append_tensor(ctx, buf, params.blocks[l].c_proj_w)
        if cfg.bias:
            _append_tensor(ctx, buf, params.blocks[l].c_proj_b)
        _append_tensor(ctx, buf, params.blocks[l].ln2_w)
        if cfg.bias:
            _append_tensor(ctx, buf, params.blocks[l].ln2_b)
        _append_tensor(ctx, buf, params.blocks[l].mlp_fc_w)
        if cfg.bias:
            _append_tensor(ctx, buf, params.blocks[l].mlp_fc_b)
        _append_tensor(ctx, buf, params.blocks[l].mlp_proj_w)
        if cfg.bias:
            _append_tensor(ctx, buf, params.blocks[l].mlp_proj_b)
    _append_tensor(ctx, buf, params.ln_f_w)
    if cfg.bias:
        _append_tensor(ctx, buf, params.ln_f_b)


def _read_params(
    ctx: DeviceContext, buf: List[UInt8], mut offset: Int, mut params: GPTParameters, cfg: GPTConfig
) raises:
    _read_tensor(ctx, buf, offset, params.wte)
    _read_tensor(ctx, buf, offset, params.wpe)
    for l in range(cfg.n_layer):
        _read_tensor(ctx, buf, offset, params.blocks[l].ln1_w)
        if cfg.bias:
            _read_tensor(ctx, buf, offset, params.blocks[l].ln1_b)
        _read_tensor(ctx, buf, offset, params.blocks[l].c_attn_w)
        if cfg.bias:
            _read_tensor(ctx, buf, offset, params.blocks[l].c_attn_b)
        _read_tensor(ctx, buf, offset, params.blocks[l].c_proj_w)
        if cfg.bias:
            _read_tensor(ctx, buf, offset, params.blocks[l].c_proj_b)
        _read_tensor(ctx, buf, offset, params.blocks[l].ln2_w)
        if cfg.bias:
            _read_tensor(ctx, buf, offset, params.blocks[l].ln2_b)
        _read_tensor(ctx, buf, offset, params.blocks[l].mlp_fc_w)
        if cfg.bias:
            _read_tensor(ctx, buf, offset, params.blocks[l].mlp_fc_b)
        _read_tensor(ctx, buf, offset, params.blocks[l].mlp_proj_w)
        if cfg.bias:
            _read_tensor(ctx, buf, offset, params.blocks[l].mlp_proj_b)
    _read_tensor(ctx, buf, offset, params.ln_f_w)
    if cfg.bias:
        _read_tensor(ctx, buf, offset, params.ln_f_b)


def save_checkpoint(
    ctx: DeviceContext, path: String, model: GPT, step: Int, val_loss: Float32
) raises:
    """Serialize `GPT` config, step, val_loss, and all weights to an `NGPT` v1 file."""
    var buf = List[UInt8]()
    buf.append(UInt8(ord("N")))
    buf.append(UInt8(ord("G")))
    buf.append(UInt8(ord("P")))
    buf.append(UInt8(ord("T")))
    _append_i32(buf, Int32(1))  # version 1 (weights only)
    _append_i32(buf, Int32(model.config.block_size))
    _append_i32(buf, Int32(model.config.vocab_size))
    _append_i32(buf, Int32(model.config.n_layer))
    _append_i32(buf, Int32(model.config.n_head))
    _append_i32(buf, Int32(model.config.n_embd))
    _append_i32(buf, Int32(1) if model.config.bias else Int32(0))
    _append_f32(buf, model.config.dropout)
    _append_i32(buf, Int32(step))
    _append_f32(buf, val_loss)
    var flags = Int32(2) if model.config.use_rope else Int32(0)
    _append_i32(buf, flags)  # flags: bit 1 = use_rope

    _append_params(ctx, buf, model.params, model.config)

    with open(path, "w") as f:
        f.write_bytes(buf)


def save_checkpoint_with_opt(
    ctx: DeviceContext,
    path: String,
    model: GPT,
    opt: AdamWState,
    step: Int,
    val_loss: Float32,
) raises:
    """Serialize `GPT` weights AND `AdamWState` (`m`, `v`) to an `NGPT` v2 file."""
    var buf = List[UInt8]()
    buf.append(UInt8(ord("N")))
    buf.append(UInt8(ord("G")))
    buf.append(UInt8(ord("P")))
    buf.append(UInt8(ord("T")))
    _append_i32(buf, Int32(2))  # version 2 (supports optimizer state)
    _append_i32(buf, Int32(model.config.block_size))
    _append_i32(buf, Int32(model.config.vocab_size))
    _append_i32(buf, Int32(model.config.n_layer))
    _append_i32(buf, Int32(model.config.n_head))
    _append_i32(buf, Int32(model.config.n_embd))
    _append_i32(buf, Int32(1) if model.config.bias else Int32(0))
    _append_f32(buf, model.config.dropout)
    _append_i32(buf, Int32(step))
    _append_f32(buf, val_loss)
    var flags = Int32(1) | (Int32(2) if model.config.use_rope else Int32(0))
    _append_i32(buf, flags)  # flags: bit 0 = has_opt_state, bit 1 = use_rope

    _append_params(ctx, buf, model.params, model.config)
    _append_params(ctx, buf, opt.m, model.config)
    _append_params(ctx, buf, opt.v, model.config)

    with open(path, "w") as f:
        f.write_bytes(buf)


def _read_header(buf: List[UInt8], path: String) raises -> Tuple[GPTConfig, Int, Float32, Int, Int]:
    if len(buf) < 48:
        raise Error("load_checkpoint: file too small to be an NGPT checkpoint: " + path)
    if (
        buf[0] != UInt8(ord("N"))
        or buf[1] != UInt8(ord("G"))
        or buf[2] != UInt8(ord("P"))
        or buf[3] != UInt8(ord("T"))
    ):
        raise Error("load_checkpoint: invalid magic header (expected 'NGPT') in " + path)

    var version = Int(_read_i32(buf, 4))
    if version != 1 and version != 2:
        raise Error("load_checkpoint: unsupported version " + String(version))

    var block_size = Int(_read_i32(buf, 8))
    var vocab_size = Int(_read_i32(buf, 12))
    var n_layer = Int(_read_i32(buf, 16))
    var n_head = Int(_read_i32(buf, 20))
    var n_embd = Int(_read_i32(buf, 24))
    var bias = Int(_read_i32(buf, 28)) != 0
    var dropout = _read_f32(buf, 32)
    var step = Int(_read_i32(buf, 36))
    var val_loss = _read_f32(buf, 40)
    var flags = Int(_read_i32(buf, 44))
    var use_rope = (flags & 2) != 0
    var cfg = GPTConfig(block_size, vocab_size, n_layer, n_head, n_embd, dropout, bias, use_rope)
    return (cfg^, step, val_loss, version, flags)


def read_checkpoint_config(path: String) raises -> GPTConfig:
    """Read only the `GPTConfig` from an `NGPT` checkpoint header."""
    var buf: List[UInt8]
    with open(path, "r") as f:
        buf = f.read_bytes()
    var hdr = _read_header(buf, path)
    return hdr[0].copy()


def load_checkpoint_into(
    ctx: DeviceContext, path: String, mut gpt: GPT, mut opt: AdamWState
) raises -> Tuple[Int, Float32]:
    """Load `NGPT` v1/v2 weights and optimizer state into pre-allocated `gpt` and `opt`."""
    var buf: List[UInt8]
    with open(path, "r") as f:
        buf = f.read_bytes()

    var hdr = _read_header(buf, path)
    var cfg = hdr[0].copy()
    var step = hdr[1]
    var val_loss = hdr[2]
    var version = hdr[3]
    var flags = hdr[4]

    var offset = 48
    _read_params(ctx, buf, offset, gpt.params, cfg)
    if version == 2 and (flags & 1) != 0:
        _read_params(ctx, buf, offset, opt.m, cfg)
        _read_params(ctx, buf, offset, opt.v, cfg)
    if offset != len(buf):
        raise Error("load_checkpoint_into: unexpected trailing bytes in " + path)
    return (step, val_loss)


def load_checkpoint_weights_into(
    ctx: DeviceContext, path: String, mut gpt: GPT
) raises -> Tuple[Int, Float32]:
    """Load `NGPT` v1/v2 weights into pre-allocated `gpt`."""
    var buf: List[UInt8]
    with open(path, "r") as f:
        buf = f.read_bytes()

    var hdr = _read_header(buf, path)
    var cfg = hdr[0].copy()
    var step = hdr[1]
    var val_loss = hdr[2]
    var offset = 48
    _read_params(ctx, buf, offset, gpt.params, cfg)
    return (step, val_loss)


def load_checkpoint(
    ctx: DeviceContext, path: String, batch_size: Int, seq_len: Int
) raises -> Tuple[GPT, Int, Float32]:
    """Load an `NGPT` v1/v2 checkpoint (weights only) and return `(GPT, step, val_loss)`."""
    var buf: List[UInt8]
    with open(path, "r") as f:
        buf = f.read_bytes()

    var hdr = _read_header(buf, path)
    var cfg = hdr[0].copy()
    var step = hdr[1]
    var val_loss = hdr[2]
    var version = hdr[3]
    var flags = hdr[4]

    var effective_seq_len = seq_len if seq_len > 0 else cfg.block_size
    var gpt = GPT.create(ctx, cfg, batch_size, effective_seq_len)
    var offset = 48
    _read_params(ctx, buf, offset, gpt.params, cfg)
    if version == 1 and offset != len(buf):
        raise Error("load_checkpoint: unexpected trailing bytes in " + path)
    if version == 2 and (flags & 1) == 0 and offset != len(buf):
        raise Error("load_checkpoint: unexpected trailing bytes in " + path)

    return (gpt^, step, val_loss)


def load_checkpoint_with_opt(
    ctx: DeviceContext, path: String, batch_size: Int, seq_len: Int
) raises -> Tuple[GPT, AdamWState, Int, Float32]:
    """Load an `NGPT` v1/v2 checkpoint with optimizer state (`m`, `v` zeroed if v1)."""
    var buf: List[UInt8]
    with open(path, "r") as f:
        buf = f.read_bytes()

    var hdr = _read_header(buf, path)
    var cfg = hdr[0].copy()
    var step = hdr[1]
    var val_loss = hdr[2]
    var version = hdr[3]
    var flags = hdr[4]

    var effective_seq_len = seq_len if seq_len > 0 else cfg.block_size
    var gpt = GPT.create(ctx, cfg, batch_size, effective_seq_len)
    var opt = AdamWState.create(ctx, cfg)
    var offset = 48
    _read_params(ctx, buf, offset, gpt.params, cfg)
    if version == 2 and (flags & 1) != 0:
        _read_params(ctx, buf, offset, opt.m, cfg)
        _read_params(ctx, buf, offset, opt.v, cfg)
    if offset != len(buf):
        raise Error("load_checkpoint_with_opt: unexpected trailing bytes in " + path)

    return (gpt^, opt^, step, val_loss)
