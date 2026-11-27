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
        self.delta_pose_embedding = nn.Linear(
            in_features=args.num_pose_markers * 2,
            out_features=args.delta_pose_embedding_dim,
        )

    def forward(
        self,
        signals: torch.Tensor,
        positions: torch.Tensor,
        delta_pose: torch.Tensor,
    ):
        if signals.ndim != 3:
            raise ValueError("signals must be [B, T, V]")
        if delta_pose.ndim != 4 or delta_pose.shape[-1] != 2:
            raise ValueError("delta_pose must be [B, T, num_markers, 2]")
        if signals.shape[0] != delta_pose.shape[0]:
            raise ValueError("Batch size of signals and delta_pose must be equal")

        signals, _ = self.spatial_encoder(signals=signals, positions=positions)
        signal_embedding = self.temporal_conv_patch_embedding(signals=signals)

        B, T_delta_pose, num_markers, _ = delta_pose.shape
        pose_embedding = self.delta_pose_embedding(
            delta_pose.reshape(B, T_delta_pose, num_markers * 2)
        )

        #print(pose_embedding.shape)
        #print(pose_embedding)
        #print(pose_embedding.detach().mean())
        #print(pose_embedding.detach().std())
        #print(pose_embedding.detach().min())
        #print(pose_embedding.detach().max())

        out = None
        return out
