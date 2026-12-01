import torch


def calculate_rope(
    pos: torch.Tensor,
    dim: int,
    theta: float = 10000.0,
    dtype: torch.dtype = torch.float32,
):
    assert dim % 2 == 0, f"dimension must be even"
    indices = torch.arange(0, dim, 2, dtype=dtype, device=pos.device)
    inv_freqs = 1.0 / (theta ** (indices / dim))
    angles = pos[..., None] * inv_freqs
    return angles.cos(), angles.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack(
        [even * cos - odd * sin, odd * cos + even * sin], dim=-1
    ).flatten(-2)


def apply_rope(q, k, cos, sin):
    q_dtype = q.dtype
    k_dtype = k.dtype
    cos = cos.to(device=q.device, dtype=torch.float32)
    sin = sin.to(device=q.device, dtype=torch.float32)
    q = _rotate(q.float(), cos, sin).to(q_dtype)
    k = _rotate(k.float(), cos, sin).to(k_dtype)
    return q, k
