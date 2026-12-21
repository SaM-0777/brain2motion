import torch
import torch.nn as nn

from brain2motion.humancoin.config import Args
from brain2motion.humancoin.rope import calculate_rope
from brain2motion.humancoin.transformer import TransformerBlock
from brain2motion.humancoin.encoder import EEGEncoder, MotionEncoder, TimeEmbedding


class Model(nn.Module):
    def __init__(self, args: Args) -> None:
        super().__init__()

        self.device = args.device
        self.dtype = args.dtype
        self.eeg_encoder = EEGEncoder(
            channels=args.channels,
            dim=args.dim,
            kernel_sizes=args.kernel_sizes,
            stride=args.stride,
            num_blocks=args.num_blocks,
            num_heads=args.num_heads,
            hidden_dim=args.hidden_dim,
        )
        self.motion_encoder = MotionEncoder(
            in_channels=args.motion_channels,
            dim=args.motion_dim,
            rate=args.motion_rate,
        )
        self.time_embedding = TimeEmbedding(dim=args.dim)

        self.num_context_eeg_tokens = int(round(args.context_sec * args.rate))
        self.num_context_motion_tokens = int(round(args.context_sec * args.motion_rate))
        self.num_target_eeg_tokens = int(round(args.temporal_horizon * args.rate))
        self.num_target_motion_tokens = int(
            round(args.motion_temporal_horizon * args.motion_rate)
        )
        self.num_eeg_tokens = self.num_target_eeg_tokens + self.num_context_eeg_tokens
        self.num_motion_tokens = (
            self.num_target_motion_tokens + self.num_context_motion_tokens
        )

        head_dim = args.dim // args.num_heads
        eeg_pos = (
            torch.arange(self.num_eeg_tokens) - self.num_context_eeg_tokens + 0.5
        ) * (args.motion_rate / args.rate)
        target_pos = (
            torch.arange(self.num_motion_tokens) - self.num_context_motion_tokens + 0.5
        )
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
            nn.Linear(args.dim, args.motion_channels),
        )
        nn.init.zeros_(self.head[1].weight)  # type: ignore
        nn.init.zeros_(self.head[1].bias)  # type: ignore

        self.motion_channels = args.motion_channels
        self.sampling_steps = args.sampling_steps

    def forward(
        self,
        eeg_signals: torch.Tensor,
        motion: torch.Tensor,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if eeg_signals.ndim != 3:
            raise ValueError(f"EEG signals input must have the shape [B, C, T]")
        if motion.ndim != 3:
            raise ValueError(f"Motion input must have the shape [B, T, C]")

        B, T, _ = motion.shape

        eeg_cos = self.rope_cos[: self.num_eeg_tokens]  # type: ignore[index]
        eeg_sin = self.rope_sin[: self.num_eeg_tokens]  # type: ignore[index]
        signals = self.eeg_encoder(eeg_signals, eeg_cos, eeg_sin)

        times = (
            torch.rand(B, T, device=motion.device, dtype=motion.dtype)
            if t is None
            else t
        )
        noise = torch.randn_like(motion) if noise is None else noise

        times = times.to(device=motion.device, dtype=motion.dtype)
        if times.ndim == 1:
            times = times[:, None].expand(B, T)
        noise = noise.to(device=motion.device, dtype=motion.dtype)

        level = times.unsqueeze(-1)  # B, T, 1
        velocity = noise - motion
        t_emb = self.time_embedding(times)  # B, T, D
        noisy_motion = (1 - level) * motion + level * noise
        motion = self.motion_encoder(noisy_motion)

        for block in self.blocks:
            signals, motion = block(
                signals, motion, t_emb, self.rope_cos, self.rope_sin
            )

        prediction = self.head(motion)
        return prediction, velocity

    @torch.no_grad()
    def sample(
        self,
        eeg_signals: torch.Tensor,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        steps: int | None = None,
    ) -> torch.Tensor:
        steps = steps or self.sampling_steps
        batch = eeg_signals.shape[0]
        held = self.num_context_motion_tokens

        eeg_cos = self.rope_cos[: self.num_eeg_tokens]  # type: ignore[index]
        eeg_sin = self.rope_sin[: self.num_eeg_tokens]  # type: ignore[index]
        motion_cos = self.rope_cos[self.num_eeg_tokens :]  # type: ignore[index]
        motion_sin = self.rope_sin[self.num_eeg_tokens :]  # type: ignore[index]

        eeg = self.eeg_encoder(eeg_signals, eeg_cos, eeg_sin)

        cache = []
        for block in self.blocks:
            eeg, keys, values = block.forward_eeg(eeg, eeg_cos, eeg_sin)  # type: ignore
            cache.append((keys, values))

        motion = torch.randn(
            batch,
            self.num_motion_tokens,
            self.motion_channels,
            device=eeg_signals.device,
            dtype=eeg_signals.dtype,
        )
        is_context = context is None
        if is_context:
            context = torch.randn(
                batch,
                held,
                self.motion_channels,
                device=eeg_signals.device,
                dtype=eeg_signals.dtype,
            )
            context_level = torch.ones(
                batch, held, device=eeg_signals.device, dtype=eeg_signals.dtype
            )
        elif context_mask is not None:
            context_level = torch.where(
                context_mask.to(device=eeg_signals.device),
                torch.zeros(
                    batch, held, device=eeg_signals.device, dtype=eeg_signals.dtype
                ),
                torch.ones(
                    batch, held, device=eeg_signals.device, dtype=eeg_signals.dtype
                ),
            )
        else:
            context_level = torch.zeros(
                batch, held, device=eeg_signals.device, dtype=eeg_signals.dtype
            )
        motion[:, :held] = context

        step_size = 1.0 / steps
        for step in range(steps):
            level = torch.full(
                (batch, self.num_motion_tokens),
                1.0 - step * step_size,
                device=eeg_signals.device,
                dtype=eeg_signals.dtype,
            )
            level[:, :held] = context_level
            cond = self.time_embedding(level)
            tokens = self.motion_encoder(motion)
            for block, kv in zip(self.blocks, cache):
                tokens = block.forward_target(tokens, kv, cond, motion_cos, motion_sin)  # type: ignore
            motion = motion - step_size * self.head(tokens)
            motion[:, :held] = context

        return motion.clamp(-6.0, 6.0)
