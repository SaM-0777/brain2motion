import torch
import torch.nn as nn

from brain2motion.config import Args
from brain2motion.utils import EEGEncoder, TargetEncoder


class Model(nn.Module):
    def __init__(self, args: Args) -> None:
        super().__init__()

        self.device = args.device
        self.dtype = args.dtype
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
        self.target_encoder = TargetEncoder(
            in_channels=args.target_channels,
            dim=args.target_dim,
            rate=args.target_rate,
            temporal_horizon=args.target_temporal_horizon,
            band=args.target_band,
        )

    def forward(
        self,
        eeg_signals: torch.Tensor,
        targets: torch.Tensor | None = None,
    ):
        if eeg_signals.ndim != 3:
            raise ValueError(f"EEG signals input must have the shape [B, C, T]")

        B, T, C = eeg_signals.shape

        signals = self.eeg_encoder(eeg_signals)

        if targets is not None:
            sample = torch.rand(B, device=targets.device, dtype=targets.dtype)
            noise = torch.randn_like(targets)
            t = sample.view(-1, 1, 1)
            velocity = noise - targets
            targets = (1 - t) * targets + t * noise
            targets = self.target_encoder(targets)
            
