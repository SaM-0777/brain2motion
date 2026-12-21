import torch
import torch.nn as nn
import torch.nn.functional as F

from brain2motion.humancoin.rope import apply_rope


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        x_dtype = x.dtype
        x = x.float()
        rrms = torch.rsqrt(torch.mean(x**2, dim=-1, keepdim=True) + 1e-6)
        return (x * rrms).to(dtype=x_dtype) * self.scale


class QKNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_norm = RMSNorm(dim=dim)
        self.k_norm = RMSNorm(dim=dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.q_norm(q)
        k = self.k_norm(k)
        return q.to(v), k.to(v)


class TransformerBlock(nn.Module):
    def __init__(
        self, dim: int = 256, num_heads: int = 8, hidden_dim: int = 1024
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.signal_norm1 = nn.LayerNorm(dim)
        self.signal_qkv = nn.Linear(dim, 3 * dim)
        self.signal_qk_norm = QKNorm(self.head_dim)
        self.signal_proj = nn.Linear(dim, dim)
        self.signal_norm2 = nn.LayerNorm(dim)
        self.signal_ff = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

        self.motion_norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.motion_qkv = nn.Linear(dim, 3 * dim)
        self.motion_qk_norm = QKNorm(self.head_dim)
        self.motion_proj = nn.Linear(dim, dim)
        self.motion_norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.motion_ff = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

        self.act = nn.SiLU()
        self.modulation = nn.Linear(dim, 6 * dim)

        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def _project(self, h: torch.Tensor, qkv_layer: nn.Linear):
        B, N, _ = h.shape
        qkv = qkv_layer(h).view(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        return q, k, v

    def _merge_attention_heads(self, heads: torch.Tensor):
        return heads.transpose(1, 2).reshape(heads.shape[0], heads.shape[2], -1)

    def _modulation(self, cond):
        if cond.ndim == 2:
            cond = cond[:, None, :]
        return self.modulation(self.act(cond)).chunk(6, dim=-1)

    def forward(
        self,
        signals: torch.Tensor,
        motion: torch.Tensor,
        cond: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ):
        attn_shift, attn_scale, attn_gate, ffn_shift, ffn_scale, ffn_gate = (
            self._modulation(cond)
        )

        signal_norm = self.signal_norm1(signals)
        motion_norm = self.motion_norm1(motion) * (1 + attn_scale) + attn_shift

        signal_q, signal_k, signal_v = self._project(signal_norm, self.signal_qkv)
        motion_q, motion_k, motion_v = self._project(motion_norm, self.motion_qkv)

        signal_q, signal_k = self.signal_qk_norm(signal_q, signal_k, signal_v)
        motion_q, motion_k = self.motion_qk_norm(motion_q, motion_k, motion_v)

        q = torch.cat([signal_q, motion_q], dim=2)
        k = torch.cat([signal_k, motion_k], dim=2)
        v = torch.cat([signal_v, motion_v], dim=2)

        q, k = apply_rope(q, k, rope_cos, rope_sin)

        signal_seqlen = signals.shape[1]
        motion_seqlen = motion.shape[1]
        total = signal_seqlen + motion_seqlen
        mask = torch.ones(total, total, dtype=torch.bool, device=signals.device)
        mask[:signal_seqlen, signal_seqlen:] = False

        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        signal_attention = attention[:, :, :signal_seqlen]
        motion_attention = attention[:, :, signal_seqlen:]

        signals = signals + self.signal_proj(
            self._merge_attention_heads(signal_attention)
        )
        motion = motion + attn_gate * self.motion_proj(
            self._merge_attention_heads(motion_attention)
        )

        signals = signals + self.signal_ff(self.signal_norm2(signals))
        motion_norm = self.motion_norm2(motion) * (1 + ffn_scale) + ffn_shift
        motion = motion + ffn_gate * self.motion_ff(motion_norm)
        return signals, motion

    def forward_eeg(
        self,
        eeg: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ):
        h = self.signal_norm1(eeg)
        q, k, v = self._project(h, self.signal_qkv)
        q, k = self.signal_qk_norm(q, k, v)
        q, k = apply_rope(q, k, rope_cos, rope_sin)
        eeg = eeg + self.signal_proj(
            self._merge_attention_heads(F.scaled_dot_product_attention(q, k, v))
        )
        eeg = eeg + self.signal_ff(self.signal_norm2(eeg))
        return eeg, k, v

    def forward_target(
        self,
        motion: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor],
        cond: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        keys, values = cache
        attn_shift, attn_scale, attn_gate, ffn_shift, ffn_scale, ffn_gate = (
            self._modulation(cond)
        )

        h = self.motion_norm1(motion) * (1 + attn_scale) + attn_shift
        q, k, v = self._project(h, self.motion_qkv)
        q, k = self.motion_qk_norm(q, k, v)
        q, k = apply_rope(q, k, rope_cos, rope_sin)

        attention = F.scaled_dot_product_attention(
            q,
            torch.cat([keys, k], dim=2),
            torch.cat([values, v], dim=2),
        )
        motion = motion + attn_gate * self.motion_proj(
            self._merge_attention_heads(attention)
        )

        h = self.motion_norm2(motion) * (1 + ffn_scale) + ffn_shift
        motion = motion + ffn_gate * self.motion_ff(h)
        return motion
