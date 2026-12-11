import torch
import torch.nn as nn

from brain2motion.egobrain_mini.config import Args
from brain2motion.egobrain_mini.rope import calculate_rope
from brain2motion.egobrain_mini.transformer import TransformerBlock
from brain2motion.egobrain_mini.utils import EEGEncoder, TargetEncoder, TimeEmbedding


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
            hidden_dim=args.hidden_dim,
        )
        self.target_encoder = TargetEncoder(
            in_channels=args.target_channels,
            dim=args.target_dim,
            rate=args.target_rate,
            temporal_horizon=args.target_temporal_horizon,
            band=args.target_band,
        )
        self.time_embedding = TimeEmbedding(dim=args.dim)

        self.num_eeg_tokens = int(round(args.temporal_horizon * args.rate))
        self.num_target_tokens = int(
            round(args.target_temporal_horizon * args.target_rate)
        )

        head_dim = args.dim // args.num_heads
        eeg_pos = (torch.arange(self.num_eeg_tokens) + 0.5) * (
            args.target_rate / args.rate
        )
        target_pos = torch.arange(self.num_target_tokens) + 0.5
        pos = torch.cat([eeg_pos, target_pos])
        cos, sin = calculate_rope(pos, head_dim, theta=args.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.blocks = nn.ModuleList(
            TransformerBlock(
                dim=args.dim,
                num_heads=args.num_heads,
                hidden_dim=args.hidden_dim,
            )
            for _ in range(args.num_transformer_blocks)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(args.dim),
            nn.Linear(args.dim, args.target_channels),
        )
        self.target_channels = args.target_channels
        self.sampling_steps = args.sampling_steps

    def forward(
        self,
        eeg_signals: torch.Tensor,
        targets: torch.Tensor,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if eeg_signals.ndim != 3:
            raise ValueError(f"EEG signals input must have the shape [B, C, T]")

        B, _, _ = eeg_signals.shape

        signals = self.eeg_encoder(eeg_signals)

        times = (
            torch.rand(B, device=targets.device, dtype=targets.dtype)
            if t is None
            else t
        )
        noise = torch.randn_like(targets) if noise is None else noise

        times = times.to(device=targets.device, dtype=targets.dtype)
        noise = noise.to(device=targets.device, dtype=targets.dtype)

        level = times.view(-1, 1, 1)
        velocity = noise - targets
        t_emb = self.time_embedding(times)
        noisy_targets = (1 - level) * targets + level * noise
        motion = self.target_encoder(noisy_targets)

        for block in self.blocks:
            signals, motion = block(
                signals, motion, t_emb, self.rope_cos, self.rope_sin
            )

        prediction = self.head(motion)
        return prediction, velocity

    @torch.no_grad()
    def sample(
        self, eeg_signals: torch.Tensor, steps: int | None = None
    ) -> torch.Tensor:
        steps = steps or self.sampling_steps
        batch = eeg_signals.shape[0]

        eeg = self.eeg_encoder(eeg_signals)
        eeg_cos = self.rope_cos[: self.num_eeg_tokens]  # type: ignore[index]
        eeg_sin = self.rope_sin[: self.num_eeg_tokens]  # type: ignore[index]
        motion_cos = self.rope_cos[self.num_eeg_tokens :]  # type: ignore[index]
        motion_sin = self.rope_sin[self.num_eeg_tokens :]  # type: ignore[index]

        cache = []
        for block in self.blocks:
            eeg, keys, values = block.forward_eeg(eeg, eeg_cos, eeg_sin)  # type: ignore
            cache.append((keys, values))

        motion = torch.randn(
            batch,
            self.num_target_tokens,
            self.target_channels,
            device=eeg_signals.device,
            dtype=eeg_signals.dtype,
        )

        step_size = 1.0 / steps
        for step in range(steps):
            level = torch.full(
                (batch,),
                1.0 - step * step_size,
                device=eeg_signals.device,
                dtype=eeg_signals.dtype,
            )
            cond = self.time_embedding(level)
            tokens = self.target_encoder(motion)
            for block, kv in zip(self.blocks, cache):
                tokens = block.forward_target(tokens, kv, cond, motion_cos, motion_sin)  # type: ignore
            motion = motion - step_size * self.head(tokens)

        return motion.clamp(-6.0, 6.0)
