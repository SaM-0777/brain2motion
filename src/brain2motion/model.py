from typing import Any

import torch
import torch.nn as nn

from brain2motion.config import Args
from brain2motion.utils import SpatialEncoder, TemporalConvLayer


class Model(nn.Module):
    def __init__(self, args: Args) -> None:
        super().__init__()

        self.spatial_encoder = SpatialEncoder(
            embedding_dim=args.spatial_encoder_embedding_dim,
            num_frequencies=args.spatial_encoder_num_frequencies,
            num_virtual_channels=args.spatial_encoder_num_virtual_channels,
        )
        self.temporal_conv = TemporalConvLayer(
            in_channles=args.temporal_conv_layer_in_channel,
            out_channels=args.temporal_conv_layer_out_channel,
            kernel_size=args.temporal_conv_layer_kernel_size,
        )

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None = None):
        out = self.spatial_encoder(signals=x, positions=pos)
        out = self.temporal_conv(x=out)
        return out
