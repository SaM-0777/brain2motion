import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        num_eeg_tokens: int = 50,
        num_target_tokens: int = 200,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ff = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )

        self.act = nn.SiLU()
        self.modulation = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

        total = num_eeg_tokens + num_target_tokens
        mask = torch.zeros(total, total, dtype=torch.bool)
        mask[:num_eeg_tokens, :num_eeg_tokens] = True
        mask[num_eeg_tokens:, :] = True
        self.register_buffer("mask", mask, persistent=False)

        eeg_rows = torch.zeros(1, total, 1)
        eeg_rows[:, :num_eeg_tokens] = 1.0
        self.register_buffer("eeg_rows", eeg_rows, persistent=False)

    def _project(self, h):
        B, N, D = h.shape
        head_dim = D // self.num_heads
        q = self.q(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        k = self.k(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        v = self.v(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        return q, k, v

    def _modulation(self, cond):
        return self.modulation(self.act(cond)).chunk(6, dim=-1)

    def _target_rows_only(self, shift, scale, gate):
        target_rows = 1 - self.eeg_rows
        shift = shift[:, None] * target_rows
        scale = scale[:, None] * target_rows
        gate = torch.where(self.eeg_rows.bool(), torch.ones_like(shift), gate[:, None])
        return shift, scale, gate

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        attn_shift, attn_scale, attn_gate, ffn_shift, ffn_scale, ffn_gate = self._modulation(cond)
        attn_shift, attn_scale, attn_gate = self._target_rows_only(attn_shift, attn_scale, attn_gate)
        ffn_shift, ffn_scale, ffn_gate = self._target_rows_only(ffn_shift, ffn_scale, ffn_gate)

        h = self.norm1(x) * (1 + attn_scale) + attn_shift
        q, k, v = self._project(h)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)
        h = h.transpose(1, 2).reshape(x.shape)
        x = x + attn_gate * self.proj(h)

        h = self.norm2(x) * (1 + ffn_scale) + ffn_shift
        x = x + ffn_gate * self.ff(h)
        return x

    def forward_eeg(self, eeg: torch.Tensor):
        h = self.norm1(eeg)
        q, k, v = self._project(h)
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(1, 2).reshape(eeg.shape)
        eeg = eeg + self.proj(h)
        eeg = eeg + self.ff(self.norm2(eeg))
        return eeg, k, v

    def forward_target(
        self,
        target: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor],
        cond: torch.Tensor,
    ) -> torch.Tensor:
        keys, values = cache
        attn_shift, attn_scale, attn_gate, ffn_shift, ffn_scale, ffn_gate = self._modulation(cond)

        h = self.norm1(target) * (1 + attn_scale[:, None]) + attn_shift[:, None]
        q, k, v = self._project(h)
        k = torch.cat([keys, k], dim=2)
        v = torch.cat([values, v], dim=2)
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(1, 2).reshape(target.shape)
        target = target + attn_gate[:, None] * self.proj(h)

        h = self.norm2(target) * (1 + ffn_scale[:, None]) + ffn_shift[:, None]
        target = target + ffn_gate[:, None] * self.ff(h)
        return target
