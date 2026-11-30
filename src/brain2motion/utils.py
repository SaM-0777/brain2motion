import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        dilation: int = 1,
        bias: bool = True,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            bias=bias,
            padding=padding if padding else 0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1d(x)
        return out


class EEGBlock(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        B, N, D = h.shape
        head_dim = D // self.num_heads

        q = self.q(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        k = self.k(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        v = self.v(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)

        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(h)
        x = x + self.ff(self.norm2(x))
        return x


class EEGEncoder(nn.Module):
    def __init__(
        self,
        channels: int = 32,
        dim: int = 256,
        kernel_size: int = 7,
        stride: int = 4,
        rate: float = 50.0,
        temporal_horizon: float = 1.0,
        num_blocks: int = 2,
        num_heads: int = 8,
        ffn_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.conv = EEGConv(
            in_channels=channels,
            out_channels=dim,
            kernel_size=7,
            stride=stride,
            padding=kernel_size // 2,
        )

        self.rate = rate
        freqs = (
            2
            * math.pi
            * torch.logspace(
                math.log10(1 / temporal_horizon), math.log10(rate / 2), dim // 2
            )
        )
        self.register_buffer("freqs", freqs)

        self.blocks = nn.ModuleList(
            EEGBlock(dim=dim, num_heads=num_heads, ffn_dim=ffn_dim)
            for _ in range(num_blocks)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.transpose(1, 2)

        t = (
            torch.arange(
                x.shape[1],
                device=x.device,
                dtype=x.dtype,
            )
            / self.rate
        )
        angles = t[:, None] * self.freqs  # type: ignore
        out = x + torch.cat([angles.sin(), angles.cos()], dim=-1)

        for block in self.blocks:
            out = block(out)

        return out


class TargetEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 24,
        dim: int = 256,
        rate: float = 200.0,
        temporal_horizon: float = 1.0,
        band: float = 25.0,
    ) -> None:
        super().__init__()
        self.rate = rate
        self.proj = nn.Linear(in_channels, dim)
        freqs = (
            2
            * math.pi
            * torch.logspace(
                math.log10(1 / temporal_horizon), math.log10(band), dim // 2
            )
        )
        self.register_buffer("freqs", freqs)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        y = self.proj(y)
        t = (
            torch.arange(
                y.shape[1],
                device=y.device,
                dtype=y.dtype,
            )
            / self.rate
        )
        angles = t[:, None] * self.freqs  # type: ignore
        return y + torch.cat([angles.sin(), angles.cos()], dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        time_factor: int = 1000,
        max_period: int = 10000,
    ) -> None:
        super().__init__()

        half = in_dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        )
        self.register_buffer("freqs", freqs)
        self.time_factor = time_factor

        self.mlp = nn.Sequential(
            nn.Linear(in_features=in_dim, out_features=out_dim),
            nn.SiLU(),
            nn.Linear(in_features=in_dim, out_features=out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t * self.time_factor
        angles = t[:None] * self.freqs  # type: ignore
        features = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return self.mlp(features)
