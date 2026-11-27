from typing import Any

import torch
import torch.nn as nn

from brain2motion.config import Args
from brain2motion.utils import EEGEncoder


class Model(nn.Module):
    def __init__(self, args: Args) -> None:
        super().__init__()

        self.eeg_encoder = EEGEncoder(
            channels=args.channels,
            dim=args.dim,
            kernel_size=args.kernel_size,
            stride=args.stride,
            rate=args.rate,
            temporal_horizon=args.temporal_horizon,
            num_blocks=args.num_blocks,
            num_heads=args.num_heads,
            ffn_dim=args.ffn_dim,
        )

    def forward(
        self,
        eeg_signals: torch.Tensor,
        targets: torch.Tensor | None = None,
    ):
        if eeg_signals.ndim != 3:
            raise ValueError(f"EEG signals input must have the shape [B, T, C]")

        B, T, C = eeg_signals.shape

        out = self.eeg_encoder(eeg_signals)

        return out
