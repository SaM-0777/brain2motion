from typing import Any

import torch
import torch.nn as nn

from brain2motion.config import Args
from brain2motion.utils import SpatialEncoder, TemporalConvPatchEmbedding


class Model(nn.Module):
    def __init__(self, args: Args) -> None:
        super().__init__()

        self.spatial_encoder = SpatialEncoder(
            embedding_dim=args.embedding_dim,
            num_frequencies=args.num_frequencies,
            num_virtual_channels=args.num_virtual_channels,
            position_scale=args.electrode_pos_scale,
        )
        self.temporal_conv_patch_embedding = TemporalConvPatchEmbedding(
            in_channles=args.temporal_conv_layer_in_channel,
            out_channels=args.temporal_conv_layer_out_channel,
            kernel_size=args.temporal_conv_layer_kernel_size,
            stride=args.temporal_conv_layer_stride,
        )

    def forward(
        self,
        signals: torch.Tensor,
        positions: torch.Tensor,
        delta_pos: torch.Tensor | None = None,
    ):
        out, _ = self.spatial_encoder(signals=signals, positions=positions)
        out = self.temporal_conv_patch_embedding(signals=out)
        # out = self.temporal_conv(x=out)
        return out
