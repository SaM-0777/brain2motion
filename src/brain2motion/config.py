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
    ffn_dim: int = 1024

    # Target encoder
    target_channels: int = 24
    target_dim: int = 256
    target_rate: float = 200.0
    target_temporal_horizon: float = 1.0
    target_band: float = 25.0

    rope_theta: float = 100.0
    num_transformer_blocks: int = 6
    sampling_steps: int = 50

    # Training
    learning_rate: float = 1e-4
    batch_size: int = 4
    num_dataset_workers: int = 0
    epochs: int = 10
    device: Literal["cuda", "mps", "cpu"] = "cuda"
    dtype: Literal["bfloat16", "fp32", "fp16"] = "bfloat16"
