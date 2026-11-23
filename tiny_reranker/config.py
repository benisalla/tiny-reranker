from dataclasses import asdict, dataclass, fields


@dataclass
class ModelConfig:
    """
    The reranker around the tiny-bert encoder (the encoder's own architecture lives in the tiny-bert checkpoint).

        text    [CLS] query [SEP] passage [SEP]                  -> encoder -> [CLS] -> score
        image   [CLS] patch_1 .. patch_P  caption [SEP]          -> encoder -> [CLS] -> score
        audio   [CLS] mel_patch_1 .. mel_patch_P  caption [SEP]  -> encoder -> [CLS] -> score
    """

    modality: str = "text"  # "text", "image" or "audio"
    max_len: int = 192  # text tokens: query + passage (text) or the caption (image / audio), with [CLS] [SEP]
    # image / audio media tokens: "patches" = a Conv2d patch embedding learned from scratch, "embedder" = tiny-embedder's
    # trained image / audio tower (its patch tokens), set by init_from=embedder, which also copies its text tower
    media_init: str = "patches"
    tower: str = ""  # media_init="embedder": the tower's tiny-embedder model_args (JSON), to rebuild it when loading
    freeze_tower: bool = True  # keep the embedder tower as trained (only the joint encoder + head learn)
    residual: bool = True  # media_init="embedder": score = tiny-embedder's similarity + a learned correction (starts at 0)

    # ---- image: square RGB pictures (tiny-embedder's 96 px center of 108 px) cut into patch_size squares ----
    image_size: int = 96
    patch_size: int = 12  # (96 / 12)^2 = 64 patches
    channels: int = 3

    # ---- audio: log-mel spectrogram (same features as tiny-embedder) cut into patch_mels x patch_frames ----
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400  # 25 ms
    hop_length: int = 160  # 10 ms -> 100 frames / s
    n_mels: int = 64
    f_min: float = 0.0
    f_max: float = 8000.0
    mel_mean: float = 0.0  # log-mel normalisation, measured on the training clips (scripts/prepare_data.py)
    mel_std: float = 1.0
    time_pool: int = 4  # average 4 frames -> 25 frames / s
    clip_seconds: float = 20.0  # longer clips are cut, shorter ones padded
    patch_mels: int = 16
    patch_frames: int = 16  # pooled frames: 0.64 s per patch -> 4 x 31 = 124 patches

    def __post_init__(self):
        assert self.modality in ("text", "image", "audio"), self.modality
        assert self.image_size % self.patch_size == 0
        assert self.n_mels % self.patch_mels == 0

    @property
    def n_frames(self):  # pooled spectrogram frames of one clip, rounded down to whole patches
        frames = int(self.clip_seconds * self.sample_rate / self.hop_length) // self.time_pool
        return max(self.patch_frames, frames - frames % self.patch_frames)

    @property
    def n_patches(self):  # P: media tokens in one sequence
        if self.modality == "image":
            return (self.image_size // self.patch_size) ** 2
        if self.modality == "audio":
            return (self.n_mels // self.patch_mels) * (self.n_frames // self.patch_frames)
        return 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class TrainConfig:
    """Everything about the optimisation loop."""

    bert_ckpt: str = "../tiny-bert/checkpoints/pretrain.pt"  # tokenizer + encoder architecture (+ weights)
    init_from: str = "bert"  # "bert": pre-trained encoder, "scratch": same architecture with random weights

    # data (scripts/prepare_data.py)
    data_dir: str = "./data"
    sources: str = "msmarco:0.4,nq:0.2,gooaq:0.2,squad:0.2"  # text: training sets and their share of a batch
    n_negatives: int = 7  # hard negatives per query: listwise softmax over 1 positive + n_negatives
    hard_negatives: float = 1.0  # image / audio: share of the training negatives that are hard (the rest random)
    batch_size: int = 16  # queries per micro-batch (each with 1 + n_negatives candidates)
    grad_accum_steps: int = 1

    # optimizer
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.98
    grad_clip: float = 1.0

    # lr schedule (linear warmup + cosine decay)
    decay_lr: bool = True
    warmup_iters: int = 300
    lr_decay_iters: int = 6000
    min_lr: float = 1e-5
    max_iters: int = 6000
    grad_checkpoint: bool = True  # recompute activations in the backward pass: far less GPU memory, ~25% slower

    # evaluation / logging / checkpointing
    eval_interval: int = 500
    eval_iters: int = 10
    eval_queries: int = 300  # validation reranking (MRR@10 for text, R@1 for image/audio) on this many queries
    log_interval: int = 50
    out_dir: str = "./checkpoints"
    ckpt_name: str = ""  # "" -> <modality>.pt

    # system
    device: str = "auto"
    dtype: str = "bfloat16"
    seed: int = 2000
