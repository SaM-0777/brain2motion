import contextlib
import math
from pathlib import Path
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import wandb

from brain2motion.humancoin.config import Args
from brain2motion.humancoin.data import HumanCOINDataset


class Trainer:
    def __init__(self, args: Args, model: nn.Module) -> None:
        self.args = args
        self.model = model
        self.device = torch.device(args.device)
        self.epochs = args.epochs
        self.batch_size = args.batch_size
        self.num_dataset_workers = args.num_dataset_workers
        self.grad_clip = args.grad_clip
        self.log_every = args.log_every
        self.val_every = args.val_every
        self.checkpoint_dir = Path(args.checkpoint_dir)
        self.save_every = args.save_every
        self.warmup_ratio = args.warmup_ratio
        self.min_lr_ratio = args.min_lr_ratio
        self.seed = args.seed
        self.log_wandb = args.log_wandb is not None

        if self.device.type == "cuda" and args.dtype in ("bfloat16", "fp16"):
            self.autocast_dtype = (
                torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
            )
        else:
            self.autocast_dtype = None

        self.generator = torch.Generator()
        self.generator.manual_seed(args.seed)
        self.run_id: str | None = None
        self.global_step = 0
        self.num_buckets = args.num_loss_buckets
        self.loss_ema: float | None = None

        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        self.criterion = nn.MSELoss()

    def _autocast(self):
        if self.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def _loader(
        self, dataset: HumanCOINDataset, epoch: int, shuffle: bool = True
    ) -> DataLoader:
        generator = torch.Generator()
        generator.manual_seed(self.seed * 100003 + epoch)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_dataset_workers,
            generator=generator if shuffle else None,
        )

    def _lr_lambda(self, total_steps: int):
        warmup_steps = max(1, int(total_steps * self.warmup_ratio))
        decay_steps = max(1, total_steps - warmup_steps)

        def schedule(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = min(1.0, (step - warmup_steps) / decay_steps)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

        return schedule

    def _sample_motion(self, motion: torch.Tensor):
        times = torch.randn(motion.shape[0], generator=self.generator)
        noise = torch.randn(motion.shape, generator=self.generator)
        return times, noise

    def train(
        self,
        trian_dataset: HumanCOINDataset,
        val_dataset: HumanCOINDataset | None = None,
    ):
        steps_per_epoch = math.ceil(len(trian_dataset) / self.batch_size)
        total_steps = self.epochs * steps_per_epoch
        start_epoch, start_step, best_val = 1, 0, float("inf")

        self.model.train()

        for epoch in range(start_epoch, self.epochs + 1):
            loader = self._loader(trian_dataset, epoch=epoch, shuffle=True)
            running, see, started = 0.0, 0, time.time()

            for eeg, motion, _ in loader:
                eeg = eeg.to(self.device, dtype=torch.float32)  # B, C, T
                motion = motion.to(self.device, dtype=torch.float32)  # B, T, C
                times, noise = self._sample_motion(motion)

                with self._autocast():
                    prediction, velocity = self.model(
                        eeg_signals=eeg, motion=motion, t=times, noise=noise
                    )
                    print(prediction.shape)

                return
