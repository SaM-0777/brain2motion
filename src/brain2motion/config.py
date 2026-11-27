from dataclasses import dataclass, Field
from typing import Literal

import torch


@dataclass
class Args:
    seed: int = 1
    dataset_id: str = "SamLegion888/AJILE12-ECOG-POS"

    # PositionalEncoder
    num_frequencies: int = 6
    embedding_dim: int = 128
    electrode_pos_scale: float = 110.0
    # SpatialEncoder
    num_virtual_channels: int = 128
    # Model
    temporal_conv_layer_in_channel: int = 128
    temporal_conv_layer_out_channel: int = 256
    temporal_conv_layer_kernel_size: int = 10
    temporal_conv_layer_stride: int = 10
    num_pose_markers: int = 9
    pose_coordinate: tuple[str, str] = ("x", "y")
    delta_pose_embedding_dim: int = 32
    # Training
    learning_rate: float = 1e-4
    batch_size: int = 4
    num_dataset_workers: int = 0
    epochs: int = 10
    device: Literal["cuda", "mps", "cpu"] = "cuda"
    dtype: Literal["bfloat16", "fp32", "fp16"] = "bfloat16"
