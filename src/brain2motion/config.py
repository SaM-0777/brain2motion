from dataclasses import dataclass, Field
from typing import Literal

import torch


@dataclass
class Args:
    dataset_id: str = "SamLegion888/AJILE12-ECOG-POS"

    # PositionalEncoder
    electrode_pos_num_frequencies: int = 32
    electrode_pos_embedding_dim: int = 256
    # SpatialEncoder
    spatial_encoder_num_virtual_channels: int = 128
    spatial_encoder_embedding_dim: int = 256
    spatial_encoder_num_frequencies: int = 32
    # Model
    temporal_conv_layer_in_channel: int = 128
    temporal_conv_layer_out_channel: int = 128
    temporal_conv_layer_kernel_size: int = 1
    # Training
    learning_rate: float = 1e-4
    batch_size: int = 4
    num_dataset_workers: int = 0
    epochs: int = 10
    device: Literal["cuda", "mps", "cpu"] = "cuda"
    dtype: Literal["bfloat16", "fp32", "fp16"] = "bfloat16"
