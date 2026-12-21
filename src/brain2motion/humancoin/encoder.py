import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain2motion.humancoin.rope import apply_rope


class EEGConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 4,
        dilation: int = 1,
        kernel_sizes: tuple[int, ...] = (7, 19, 39),
        bias: bool = True,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        self.conv = nn.ModuleList(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=k,
                stride=stride,
                padding=k // 2,
                groups=in_channels,
                bias=False,
            )
            for k in kernel_sizes
        )
        self.act = nn.GELU()
        self.spatial = nn.Conv1d(
            in_channels=in_channels * len(kernel_sizes),
            out_channels=out_channels,
            kernel_size=1,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([c(x) for c in self.conv], dim=1)
        out = self.spatial(self.act(out))
        return out


class EEGBlock(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        hidden_dim: int = 1024,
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
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(
        self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        h = self.norm1(x)
        B, N, D = h.shape
        head_dim = D // self.num_heads

        q = self.q(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        k = self.k(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        v = self.v(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, rope_cos, rope_sin)

        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(h)
        x = x + self.ff(self.norm2(x))
        return x


class EEGEncoder(nn.Module):
    def __init__(
        self,
        channels: int = 128,
        dim: int = 256,
        kernel_sizes: tuple[int, ...] = (7, 19, 39),
        stride: int = 4,
        num_blocks: int = 2,
        num_heads: int = 8,
        hidden_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.conv = EEGConv(
            in_channels=channels,
            out_channels=dim,
            stride=stride,
            kernel_sizes=kernel_sizes,
        )
        self.blocks = nn.ModuleList(
            EEGBlock(dim=dim, num_heads=num_heads, hidden_dim=hidden_dim)
            for _ in range(num_blocks)
        )

    def forward(
        self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        out = self.conv(x)
        out = out.transpose(1, 2)

        for block in self.blocks:
            out = block(out, rope_cos, rope_sin)

        return out


class MotionEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 24,
        dim: int = 256,
        rate: float = 30.0,
    ) -> None:
        super().__init__()
        self.rate = rate
        self.proj = nn.Linear(in_channels, dim)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        y = self.proj(y)
        return y


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / (half - 1)
        )
        self.register_buffer("freqs", freqs)
        self.linear1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        angles = (t * 1000.0)[..., None] * self.freqs  # B, T, D/2  # type: ignore
        features = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return self.linear2(self.act(self.linear1(features)))
