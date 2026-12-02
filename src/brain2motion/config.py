from dataclasses import dataclass, Field
from typing import Literal

import torch


@dataclass
class Args:
    seed: int = 1
    dataset_id: str = "SamLegion888/AJILE12-ECOG-POS"

    # EEG encoder
    channels: int = 32
    dim: int = 256
    kernel_size: int = 7
    stride: int = 4
    rate: float = 50.0
    temporal_horizon: float = 1.0
    num_blocks: int = 2
    num_heads: int = 8
    hidden_dim: int = 1024

    # Target encoder
    target_channels: int = 24
    target_dim: int = 256
    target_rate: float = 200.0
    target_temporal_horizon: float = 1.0
    target_band: float = 25.0

    rope_theta: float = 100.0
    num_transformer_blocks: int = 16
    sampling_steps: int = 50

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_ratio: float = 0.1
    min_lr_ratio: float = 0.1
    batch_size: int = 32
    num_dataset_workers: int = 0
    epochs: int = 10
    val_every: int = 1

    # Diagnostics
    num_loss_buckets: int = 10      # epochs report the loss split by noise level
    sample_windows: int = 64        # held-out windows the sampler is scored on
    sample_draws: int = 4           # independent sample() draws per window
    sample_every: int = 1           # epochs between sampler evaluations, 0 to disable

    # Logging
    log_every: int = 10
    log_wandb: bool = False
    wandb_project: str = "brain2motion"
    wandb_run_name: str = ""

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every: int = 0
    resume: str | None = None

    device: Literal["cuda", "mps", "cpu"] = "cuda"
    dtype: Literal["bfloat16", "fp32", "fp16"] = "bfloat16"
