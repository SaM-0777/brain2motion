import torch
import torch.nn as nn
import torch.nn.functional as F

from brain2motion.rope import apply_rope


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

        self.target_norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.target_qkv = nn.Linear(dim, 3 * dim)
        self.target_qk_norm = QKNorm(self.head_dim)
        self.target_proj = nn.Linear(dim, dim)
        self.target_norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.target_ff = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

        self.act = nn.SiLU()
        self.modulation = nn.Linear(dim, 6 * dim)

    def _project(self, h: torch.Tensor, qkv_layer: nn.Linear):
        B, N, _ = h.shape
        qkv = qkv_layer(h).view(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def _merge_attention_heads(self, heads):
        return heads.transpose(1, 2).reshape(heads.shape[0], heads.shape[2], -1)

    def _modulation(self, cond):
        return self.modulation(self.act(cond)).chunk(6, dim=-1)

    def forward(
        self,
        signals: torch.Tensor,
        targets: torch.Tensor,
        cond: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ):
        attn_shift, attn_scale, attn_gate, ffn_shift, ffn_scale, ffn_gate = (
            self._modulation(cond)
        )

        signal_norm = self.signal_norm1(signals)
        target_norm = (
            self.target_norm1(targets) * (1 + attn_scale[:, None]) + attn_shift[:, None]
        )

        signal_q, signal_k, signal_v = self._project(signal_norm, self.signal_qkv)
        target_q, target_k, target_v = self._project(target_norm, self.target_qkv)

        signal_q, signal_k = self.signal_qk_norm(signal_q, signal_k, signal_v)
        target_q, target_k = self.target_qk_norm(target_q, target_k, target_v)

        q = torch.cat([signal_q, target_q], dim=2)
        k = torch.cat([signal_k, target_k], dim=2)
        v = torch.cat([signal_v, target_v], dim=2)

        q, k = apply_rope(q, k, rope_cos, rope_sin)

        signal_seqlen = signals.shape[1]
        targets_seqlen = targets.shape[1]
        total = signal_seqlen + targets_seqlen
        mask = torch.ones(total, total, dtype=torch.bool, device=signals.device)
        mask[:signal_seqlen, signal_seqlen:] = False

        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        signal_attention = attention[:, :, :signal_seqlen]
        target_attention = attention[:, :, signal_seqlen:]

        signals = signals + self.signal_proj(
            self._merge_attention_heads(signal_attention)
        )
        targets = targets + attn_gate[:, None] * self.target_proj(
            self._merge_attention_heads(target_attention)
        )

        signals = signals + self.signal_ff(self.signal_norm2(signals))
        target_norm = (
            self.target_norm2(targets) * (1 + ffn_scale[:, None]) + ffn_shift[:, None]
        )
        targets = targets + ffn_gate[:, None] * self.target_ff(target_norm)
        return signals, targets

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
        target: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor],
        cond: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        keys, values = cache
        attn_shift, attn_scale, attn_gate, ffn_shift, ffn_scale, ffn_gate = (
            self._modulation(cond)
        )

        h = self.target_norm1(target) * (1 + attn_scale[:, None]) + attn_shift[:, None]
        q, k, v = self._project(h, self.target_qkv)
        q, k = self.target_qk_norm(q, k, v)
        q, k = apply_rope(q, k, rope_cos, rope_sin)

        attended = F.scaled_dot_product_attention(
            q,
            torch.cat([keys, k], dim=2),
            torch.cat([values, v], dim=2),
        )
        target = target + attn_gate[:, None] * self.target_proj(
            self._merge_attention_heads(attended)
        )

        h = self.target_norm2(target) * (1 + ffn_scale[:, None]) + ffn_shift[:, None]
        target = target + ffn_gate[:, None] * self.target_ff(h)
        return target
