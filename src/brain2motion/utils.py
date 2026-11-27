import math
from typing import Any
import torch
import torch.nn as nn


class ElectrodePositionEncoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_frequencies: int,
        scale: float = 110.0,
    ) -> None:
        super().__init__()
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.embedding_dim = embedding_dim
        self.scale = scale
        frequencies = 2.0 ** torch.arange(num_frequencies)
        self.register_buffer("frequencies", frequencies)
        fourier_dim = 3 * num_frequencies * 2
        self.projection = nn.Linear(fourier_dim, embedding_dim)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        positions = positions / self.scale
        phase = (
            math.pi * positions.unsqueeze(-1) * self.frequencies
        )  # pyright: ignore[reportOperatorIssue]
        fourier_features = torch.stack(
            [
                torch.sin(phase),
                torch.cos(phase),
            ],
            dim=-1,
        )
        fourier_features = fourier_features.flatten(start_dim=2)
        positional_features = self.projection(fourier_features)

        return positional_features


class SpatialEncoder(nn.Module):
    def __init__(
        self,
        num_virtual_channels: int,
        embedding_dim: int,
        num_frequencies: int,
        position_scale: float,
    ) -> None:
        super().__init__()
        self.num_virtual_channels = num_virtual_channels
        self.embedding_dim = embedding_dim
        self.position_encoder = ElectrodePositionEncoder(
            embedding_dim=embedding_dim,
            num_frequencies=num_frequencies,
            scale=position_scale,
        )
        self.virtual_channels = nn.Parameter(
            torch.randn(num_virtual_channels, embedding_dim) * (embedding_dim**-0.5)
        )

    def forward(
        self,
        signals: torch.Tensor,
        positions: torch.Tensor,
        electrode_mask: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        signals:        [B, T, C]
        positions:      [B, C, 3]
        electrode_mask: [B, C], True for valid electrodes

        Returns:
            virtual_signals: [B, T, V]
            spatial_weights: [B, V, C] (optional)
        """

        if len(signals.shape) != 3:
            raise ValueError("signals must have shape [B, T, C]")
        if len(positions.shape) != 3 or positions.shape[-1] != 3:
            raise ValueError("positions must have shape [B, C, 3]")
        batch_size, _, num_electrodes = signals.shape
        if positions.shape[:2] != (batch_size, num_electrodes):
            raise ValueError(
                "positions must match the batch size and electrode count " "of signals"
            )
        position_features = self.position_encoder(positions)
        scores = torch.einsum("vd,bcd->bvc", self.virtual_channels, position_features)
        scores = scores / (self.embedding_dim**0.5)
        if electrode_mask is not None:
            if electrode_mask.shape != (batch_size, num_electrodes):
                raise ValueError("electrode_mask must have shape [B, C]")
            if not electrode_mask.any(dim=-1).all():
                raise ValueError(
                    "Each sample must contain at least one valid electrode"
                )
            scores = scores.masked_fill(
                ~electrode_mask[:, None, :],
                torch.finfo(scores.dtype).min,
            )
        spatial_weights = torch.softmax(scores, dim=-1)
        signals = signals.transpose(1, 2)
        virtual_signals = torch.bmm(spatial_weights, signals)
        virtual_signals = virtual_signals.transpose(1, 2)

        if return_weights:
            return virtual_signals, spatial_weights

        return virtual_signals, None


class TemporalConvPatchEmbedding(nn.Module):
    def __init__(
        self,
        in_channles: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        dilation: int = 1,
        bias: bool = True,
        padding: int | None = None,
        dropout: float | None = None,
    ) -> None:
        super().__init__()
        if min(kernel_size, stride, dilation) < 1:
            raise ValueError("kernel_size, stride and dilation must be >1")
        self.in_channels = in_channles
        self.conv1 = nn.Conv1d(
            in_channels=in_channles,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=padding if padding is not None else 0,
            bias=bias,
        )

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """
        signals:        [B, T, V]

        Returns:
            patch_tokens: [B, N, D]
        """

        if signals.ndim != 3:
            raise ValueError("signals must be [B, T, V]")
        if signals.shape[-1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} channels, got {signals.shape[-1]}"
            )
        out = signals.transpose(1, 2).contiguous()  # [B, V, T]
        out = self.conv1(out)  # [B, D, N]
        return out.transpose(1, 2).contiguous()  # [B, N, D]


class PoseEmbedding(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()

    def forward(self, delta_pose: torch.Tensor):
        pass
