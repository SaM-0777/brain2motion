import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 8, ffn_dim: int = 2048) -> None:
        super().__init__()

        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)

        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

        self.act = nn.SiLU()
        self.modulation = nn.Linear(dim, 6 * dim)

    def _modulation(self, t_embeds: torch.Tensor):
        return self.modulation(self.act(t_embeds)).chunk(6, dim=-1)

    def _prepare_inputs(self):
        pass

    def forward(
        self,
        signals: torch.Tensor,
        targets: torch.Tensor,
        t_embeds: torch.Tensor,
    ):
        attn_shift, attn_scale, attn_gate, ffn_shift, ffn_scale, ffn_gate = (
            self._modulation(t_embeds)
        )
