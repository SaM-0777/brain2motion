import torch
import torch.nn as nn
import torch.nn.functional as F

from brain2motion.egobrain_mini.rope import apply_rope


class TransformerBlock(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 8, hidden_dim: int = 1024) -> None:
        super().__init__()
        self.num_heads = num_heads

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

        self.act = nn.SiLU()
        self.modulation = nn.Linear(dim, 6 * dim)

    def _project(self, h):
        B, N, D = h.shape
        head_dim = D // self.num_heads
        q = self.q(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        k = self.k(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        v = self.v(h).view(B, N, self.num_heads, head_dim).transpose(1, 2)
        return q, k, v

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

        signal_norm = self.norm1(signals)
        target_norm = (
            self.norm1(targets) * (1 + attn_scale[:, None]) + attn_shift[:, None]
        )

        signal_q, signal_k, signal_v = self._project(signal_norm)
        target_q, target_k, target_v = self._project(target_norm)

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

        signals = signals + self.proj(self._merge_attention_heads(signal_attention))
        targets = targets + attn_gate[:, None] * self.proj(
            self._merge_attention_heads(target_attention)
        )

        signals = signals + self.ff(self.norm2(signals))
        target_norm = (
            self.norm2(targets) * (1 + ffn_scale[:, None]) + ffn_shift[:, None]
        )
        targets = targets + ffn_gate[:, None] * self.ff(target_norm)
        return signals, targets

    def forward_eeg(
        self,
        eeg: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ):
        h = self.norm1(eeg)
        q, k, v = self._project(h)
        q, k = apply_rope(q, k, rope_cos, rope_sin)
        eeg = eeg + self.proj(
            self._merge_attention_heads(F.scaled_dot_product_attention(q, k, v))
        )
        eeg = eeg + self.ff(self.norm2(eeg))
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

        h = self.norm1(target) * (1 + attn_scale[:, None]) + attn_shift[:, None]
        q, k, v = self._project(h)
        q, k = apply_rope(q, k, rope_cos, rope_sin)
        attended = F.scaled_dot_product_attention(
            q,
            torch.cat([keys, k], dim=2),
            torch.cat([values, v], dim=2),
        )
        target = target + attn_gate[:, None] * self.proj(
            self._merge_attention_heads(attended)
        )

        h = self.norm2(target) * (1 + ffn_scale[:, None]) + ffn_shift[:, None]
        target = target + ffn_gate[:, None] * self.ff(h)
        return target
