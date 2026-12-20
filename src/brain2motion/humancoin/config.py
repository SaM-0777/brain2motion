from dataclasses import dataclass
from typing import Literal

@dataclass
class Args:
    seed: int = 1

    # EEG encoder
    channels: int = 128
    dim: int = 256
    kernel_size: int = 7
    stride: int = 4
    rate: float = 62.5
    temporal_horizon: float = 8.0
    num_blocks: int = 2
    num_heads: int = 8
    hidden_dim: int = 1024

    # Target encoder
    motion_channels: int = 24
    motion_dim: int = 256
    motion_rate: float = 30.0
    motion_temporal_horizon: float = 8.0
    motion_band: float = 12.0

    rope_theta: float = 100.0
    num_transformer_blocks: int = 16
    sampling_steps: int = 50

    # Context
    context_sec: float = 2.0
    context_clean_prob: float = 0.15
    context_full_prob: float = 0.15
    context_small_max: float = 0.15
    sampling_stride_sec: float = 1.0
    sampling_keep_sec: float = 1.0

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    warmup_ratio: float = 0.03
    min_lr_ratio: float = 0.05
    batch_size: int = 32
    num_dataset_workers: int = 0
    epochs: int = 30
    val_every: int = 1
    timestep_sampling: Literal["uniform", "logit_normal"] = "logit_normal"
    timestep_mean: float = 0.0
    timestep_std: float = 1.0
    ema_decay: float = 0.999
    smooth_velocity: float = 2.5
    smooth_acceleration: float = 1.25
    smooth_cap: float = 0.2

    # Diagnostics
    num_loss_buckets: int = 10      # epochs report the loss split by noise level
    sample_windows: int = 64        # held-out windows the sampler is scored on
    sample_draws: int = 4           # independent sample() draws per window
    sample_every: int = 1           # epochs between sampler evaluations, 0 to disable
    roll_episodes: int = 2          # episodes rolled end to end each evaluation
    roll_windows: int = 8           # consecutive windows kept per rolled episode
    roll_draws: int = 1             # draws per rolled window

    # Logging
    log_every: int = 10
    log_wandb: bool = False
    wandb_project: str = "brain2motion-humancoin"
    wandb_run_name: str = ""

    # Checkpointing
    checkpoint_dir: str = "checkpoints-humancoin"
    save_every: int = 0
    resume: str | None = None
    select_metric: str = "roll/r2_mean"

    device: Literal["cuda", "mps", "cpu"] = "cuda"
    dtype: Literal["bfloat16", "fp32", "fp16"] = "bfloat16"
