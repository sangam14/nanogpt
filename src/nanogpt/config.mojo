"""Model and training configuration structs for nanoGPT."""


struct GPTConfig(Copyable, Movable):
    """Hyperparameters defining a GPT-2 / nanoGPT Transformer model."""

    var block_size: Int
    """Maximum context length (sequence length T)."""
    var vocab_size: Int
    """Number of tokens in the vocabulary."""
    var n_layer: Int
    """Number of Transformer decoder blocks."""
    var n_head: Int
    """Number of attention heads per block (must divide n_embd)."""
    var n_embd: Int
    """Embedding / residual stream dimension C."""
    var dropout: Float32
    """Dropout probability during training (0.0 disables dropout)."""
    var bias: Bool
    """Whether Linear and LayerNorm layers include bias parameters."""
    var use_rope: Bool
    """Use Rotary Position Embeddings (RoPE) instead of learned wpe."""
    var rope_theta: Float32
    """Base frequency for RoPE."""
    var mtp_n: Int
    """Number of future tokens predicted per position (1 = standard NTP)."""

    def __init__(
        out self,
        block_size: Int = 1024,
        vocab_size: Int = 50257,
        n_layer: Int = 12,
        n_head: Int = 12,
        n_embd: Int = 768,
        dropout: Float32 = 0.0,
        bias: Bool = True,
        use_rope: Bool = False,
        rope_theta: Float32 = 10000.0,
        mtp_n: Int = 1,
    ):
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        self.bias = bias
        self.use_rope = use_rope
        self.rope_theta = rope_theta
        self.mtp_n = mtp_n

    @staticmethod
    def shakespeare_char_default() -> GPTConfig:
        """Default nanoGPT config for character-level TinyShakespeare."""
        return GPTConfig(
            block_size=256,
            vocab_size=65,
            n_layer=6,
            n_head=6,
            n_embd=384,
            dropout=0.2,
            bias=False,
        )

    @staticmethod
    def gpt2_124m() -> GPTConfig:
        """Standard OpenAI / HuggingFace GPT-2 (124M parameters) config."""
        return GPTConfig(
            block_size=1024,
            vocab_size=50257,
            n_layer=12,
            n_head=12,
            n_embd=768,
            dropout=0.0,
            bias=True,
        )


struct ViTConfig(Copyable, Movable):
    """Hyperparameters defining a Vision Transformer (ViT) image classifier."""

    var img_size: Int
    var patch_size: Int
    var in_chans: Int
    var num_classes: Int
    var n_layer: Int
    var n_head: Int
    var n_embd: Int
    var dropout: Float32
    var bias: Bool

    def __init__(
        out self,
        img_size: Int = 32,
        patch_size: Int = 4,
        in_chans: Int = 3,
        num_classes: Int = 10,
        n_layer: Int = 4,
        n_head: Int = 4,
        n_embd: Int = 128,
        dropout: Float32 = 0.1,
        bias: Bool = True,
    ):
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.num_classes = num_classes
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        self.bias = bias

    def num_patches(self) -> Int:
        var grid = self.img_size // self.patch_size
        return grid * grid

    def seq_len(self) -> Int:
        """Sequence length = 1 ([CLS] token) + num_patches()."""
        return 1 + self.num_patches()

    def patch_dim(self) -> Int:
        """Flattened pixel dimension per patch: patch_size * patch_size * in_chans."""
        return self.patch_size * self.patch_size * self.in_chans

    @staticmethod
    def cifar10_default() -> ViTConfig:
        """Compact ViT config for CIFAR-10 (32x32 RGB, 4x4 patches -> 65 tokens)."""
        return ViTConfig(
            img_size=32,
            patch_size=4,
            in_chans=3,
            num_classes=10,
            n_layer=4,
            n_head=4,
            n_embd=128,
            dropout=0.1,
            bias=True,
        )


struct TrainConfig(Copyable, Movable):
    """Hyperparameters for the AdamW + cosine-decay training loop."""

    var batch_size: Int
    var max_iters: Int
    var learning_rate: Float32
    var min_lr: Float32
    var warmup_iters: Int
    var lr_decay_iters: Int
    var weight_decay: Float32
    var beta1: Float32
    var beta2: Float32
    var grad_clip: Float32
    var grad_accum_steps: Int
    var eval_interval: Int
    var eval_iters: Int
    var seed: UInt64

    def __init__(
        out self,
        batch_size: Int = 16,
        max_iters: Int = 2000,
        learning_rate: Float32 = 1e-3,
        min_lr: Float32 = 1e-4,
        warmup_iters: Int = 100,
        lr_decay_iters: Int = 2000,
        weight_decay: Float32 = 0.1,
        beta1: Float32 = 0.9,
        beta2: Float32 = 0.99,
        grad_clip: Float32 = 1.0,
        grad_accum_steps: Int = 1,
        eval_interval: Int = 250,
        eval_iters: Int = 20,
        seed: UInt64 = 1337,
    ):
        self.batch_size = batch_size
        self.max_iters = max_iters
        self.learning_rate = learning_rate
        self.min_lr = min_lr
        self.warmup_iters = warmup_iters
        self.lr_decay_iters = lr_decay_iters
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.grad_clip = grad_clip
        self.grad_accum_steps = grad_accum_steps
        self.eval_interval = eval_interval
        self.eval_iters = eval_iters
        self.seed = seed
