import contextlib
from dataclasses import asdict
import itertools
import json
import math
import os
from pathlib import Path
import random
import time
from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from safetensors.torch import load_file, save_file
from tqdm import tqdm
import wandb

from brain2motion.humancoin.config import Args
from brain2motion.humancoin.data import HumanCOINDataset


class Trainer:
    scheduler: torch.optim.lr_scheduler.LambdaLR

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
        self.log_wandb = args.log_wandb
        self.smooth_velocity = args.smooth_velocity
        self.smooth_acceleration = args.smooth_acceleration
        self.smooth_cap = args.smooth_cap
        self.timestep_sampling = args.timestep_sampling
        self.timestep_mean = args.timestep_mean
        self.timestep_std = args.timestep_std
        self.ema_decay = args.ema_decay
        self.select_metric = args.select_metric
        self.context_clean_prob = args.context_clean_prob
        self.context_full_prob = args.context_full_prob
        self.context_small_max = args.context_small_max
        self.context_tokens = int(round(args.context_sec * args.motion_rate))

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
        self.save_dtype = self._save_dtype()
        print(
            f"checkpoints are written as {str(self.save_dtype).replace('torch.', '')}"
        )

        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        self.criterion = nn.MSELoss()
        self.select_higher_is_better = self._higher_is_better(self.select_metric)
        self.ema: dict[str, torch.Tensor] | None = (
            {
                name: parameter.detach().clone().float()
                for name, parameter in self.model.named_parameters()
            }
            if self.ema_decay > 0
            else None
        )

    @staticmethod
    def _higher_is_better(name: str) -> bool:
        lowered = name.lower()
        return "r2" in lowered or "corr" in lowered

    def _update_ema(self) -> None:
        if self.ema is None:
            return
        decay = min(
            self.ema_decay, (1.0 + self.global_step) / (10.0 + self.global_step)
        )
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                averaged = self.ema.get(name)
                if averaged is not None:
                    averaged.mul_(decay).add_(
                        parameter.detach().float(), alpha=1.0 - decay
                    )

    @contextlib.contextmanager
    def _ema_weights(self):
        if self.ema is None:
            yield
            return
        backup = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
            if name in self.ema
        }
        try:
            with torch.no_grad():
                for name, parameter in self.model.named_parameters():
                    averaged = self.ema.get(name)
                    if averaged is not None:
                        parameter.copy_(averaged)
            yield
        finally:
            with torch.no_grad():
                for name, parameter in self.model.named_parameters():
                    original = backup.get(name)
                    if original is not None:
                        parameter.copy_(original)

    def _autocast(self):
        if self.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def _save_dtype(self) -> torch.dtype:
        try:
            probe = torch.ones(2, 2, dtype=torch.bfloat16, device=self.device)
            total = float((probe @ probe).sum().item())
        except RuntimeError, TypeError:
            return torch.float32
        return torch.bfloat16 if total == 8.0 else torch.float32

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

    def _sample_levels(self, motion: torch.Tensor, history: torch.Tensor):
        batch, total = motion.shape[:2]
        held = self.context_tokens
        level = torch.zeros(batch, total)

        available = torch.arange(held)[None, :] >= (
            held - history[:, None].long().cpu()
        )
        draw = torch.rand(batch, 1, generator=self.generator)
        small = (
            torch.rand(batch, held, generator=self.generator) * self.context_small_max
        )
        clean = draw < self.context_clean_prob
        full = (draw >= self.context_clean_prob) & (
            draw < self.context_clean_prob + self.context_full_prob
        )
        context = torch.where(clean, torch.zeros_like(small), small)
        context = torch.where(full, torch.ones_like(context), context)
        level[:, :held] = torch.where(available, context, torch.ones_like(context))

        if self.timestep_sampling == "logit_normal":
            normal = torch.randn(batch, 1, generator=self.generator)
            base = torch.sigmoid(normal * self.timestep_std + self.timestep_mean)
        else:
            base = torch.rand(batch, 1, generator=self.generator)
        level[:, held:] = base.clamp(1e-5, 1.0 - 1e-5)

        noise = torch.randn(motion.shape, generator=self.generator)
        return level, noise

    def _smoothness(
        self,
        prediction: torch.Tensor,
        motion: torch.Tensor,
        noise: torch.Tensor,
        times: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        held = self.context_tokens
        level = (
            times[:, held:].to(device=motion.device, dtype=torch.float32).unsqueeze(-1)
        )
        target = motion[:, held:].float()
        estimate = (
            (1.0 - level) * target
            + level * noise[:, held:].to(device=motion.device, dtype=torch.float32)
            - level * prediction[:, held:].float()
        )

        seam = motion[:, held - 2 : held].float()
        est_full = torch.cat([seam, estimate], dim=1)
        tgt_full = torch.cat([seam, target], dim=1)

        first_difference = (est_full[:, 2:] - est_full[:, 1:-1]) - (
            tgt_full[:, 2:] - tgt_full[:, 1:-1]
        )
        second_difference = (
            est_full[:, 2:]
            - 2.0 * est_full[:, 1:-1]
            + est_full[:, :-2]
            - (tgt_full[:, 2:] - 2.0 * tgt_full[:, 1:-1] + tgt_full[:, :-2])
        )

        has_ctx = (times[:, held - 1] < 0.99).to(device=motion.device)
        m1 = torch.ones_like(first_difference)
        m1[~has_ctx, 0] = 0.0
        m2 = torch.ones_like(second_difference)
        m2[~has_ctx, :2] = 0.0

        weight = (1.0 - level).clamp(min=0.0)
        velocity_term = (
            weight * first_difference.square() * m1
        ).sum() / m1.sum().clamp_min(1.0)
        acceleration_term = (
            weight * second_difference.square() * m2
        ).sum() / m2.sum().clamp_min(1.0)
        return velocity_term, acceleration_term

    def _smooth_loss(
        self,
        velocity_term: torch.Tensor,
        acceleration_term: torch.Tensor,
        data_loss: torch.Tensor,
    ) -> torch.Tensor:
        smooth_loss = (
            self.smooth_velocity * velocity_term
            + self.smooth_acceleration * acceleration_term
        )
        if self.smooth_cap > 0:
            limit = self.smooth_cap * data_loss.detach()
            scale = torch.clamp(limit / (smooth_loss.detach() + 1e-12), max=1.0)
            smooth_loss = scale * smooth_loss
        return smooth_loss

    def _rng_state(self) -> dict:
        numpy_state = np.random.get_state()
        state = {
            "generator": self.generator.get_state(),
            "torch": torch.get_rng_state(),
            "python": random.getstate(),
            "numpy": (
                numpy_state[0],
                numpy_state[1].tolist(),
                int(numpy_state[2]),
                int(numpy_state[3]),
                float(numpy_state[4]),
            ),
        }
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    def _set_rng_state(self, state: dict) -> None:
        name, keys, position, has_gauss, cached = state["numpy"]
        self.generator.set_state(state["generator"])
        torch.set_rng_state(state["torch"])
        random.setstate(state["python"])
        np.random.set_state(
            (name, np.array(keys, dtype=np.uint32), position, has_gauss, cached)
        )
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])

    def _statistics(
        self, prediction: torch.Tensor, velocity: torch.Tensor, times: torch.Tensor
    ) -> dict:
        with torch.no_grad():
            error = (prediction.detach().float() - velocity.detach().float()).square()
            prediction = prediction.detach().float()
            velocity = velocity.detach().float()

            return {
                "mse": error.mean().item(),
                "mae": error.sqrt().mean().item(),
                "prediction_std": prediction.std().item(),
                "target_std": velocity.std().item(),
                "correlation": torch.corrcoef(
                    torch.stack([prediction.flatten(), velocity.flatten()])
                )[0, 1].item(),
                "t_mean": times.mean().item(),
                "t_std": times.std().item(),
                "per_sample": error.mean(dim=-1).reshape(-1).cpu(),
                "buckets": (times.clamp(0.0, 1.0 - 1e-6) * self.num_buckets)
                .long()
                .reshape(-1)
                .cpu(),
            }

    def _paths(self, name: str) -> dict[str, Path]:
        stem = Path(name).stem
        return {
            "model": self.checkpoint_dir / f"{stem}.safetensors",
            "optimizer": self.checkpoint_dir / f"{stem}.optimizer.pt",
            "rng": self.checkpoint_dir / f"{stem}.rng.pt",
            "scheduler": self.checkpoint_dir / f"{stem}.scheduler.pt",
            "state": self.checkpoint_dir / f"{stem}.json",
        }

    @staticmethod
    def _atomic(path: Path, write: Callable[[Path], object]) -> None:
        temporary = path.with_name(f"{path.stem}.tmp{path.suffix}")
        write(temporary)
        os.replace(temporary, path)
        os.chmod(path, 0o644)

    def _save(
        self,
        name: str,
        epoch: int,
        step_in_epoch: int,
        best_val: float,
        total_steps: int,
    ) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        paths = self._paths(name)

        weights = {}
        parameters = {name for name, _ in self.model.named_parameters()}
        for key, value in self.model.state_dict().items():
            tensor = value.detach().contiguous()
            if key in parameters and tensor.is_floating_point():
                tensor = tensor.to(self.save_dtype).contiguous()
            weights[key] = tensor
        self._atomic(paths["model"], lambda path: save_file(weights, str(path)))
        if self.ema is not None:
            averaged_weights = {}
            for key, value in self.model.state_dict().items():
                averaged = self.ema.get(key)
                tensor = (
                    averaged if averaged is not None else value.detach()
                ).contiguous()
                if key in parameters and tensor.is_floating_point():
                    tensor = tensor.to(self.save_dtype).contiguous()
                averaged_weights[key] = tensor
            ema_path = self.checkpoint_dir / f"{Path(name).stem}.ema.safetensors"
            self._atomic(
                ema_path,
                lambda path: save_file(averaged_weights, str(path)),
            )
        self._atomic(
            paths["optimizer"],
            lambda path: torch.save(self.optimizer.state_dict(), path),
        )
        self._atomic(paths["rng"], lambda path: torch.save(self._rng_state(), path))
        self._atomic(
            paths["scheduler"],
            lambda path: torch.save(self.scheduler.state_dict(), path),
        )

        state = {
            "format": "brain2motion-1",
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "global_step": self.global_step,
            "best_val": best_val,
            "select_metric": self.select_metric,
            "total_steps": total_steps,
            "loss_ema": self.loss_ema,
            "wandb_run_id": self.run_id,
            "args": asdict(self.args),
        }
        self._atomic(
            paths["state"],
            lambda path: path.write_text(json.dumps(state, indent=2, default=str)),
        )

    def _load(self, total_steps: int, steps_per_epoch: int):
        if not self.args.resume:
            self.args.resume = "checkpoints"

        resume = Path(self.args.resume)
        if resume.is_dir():
            resume = resume / "last.safetensors"
        if resume.suffix != ".safetensors":
            resume = resume.with_suffix(".safetensors")
        if not resume.exists():
            raise FileNotFoundError(f"no checkpoint at {resume}")

        paths = self._paths(resume.name)
        missing = [path.name for path in paths.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"incomplete checkpoint at {resume}, missing {', '.join(missing)}"
            )

        self.model.load_state_dict(load_file(str(paths["model"])))
        if self.ema is not None:
            ema_path = paths["model"].with_name(
                f"{paths['model'].stem}.ema.safetensors"
            )
            if ema_path.exists():
                self.ema = {
                    key: value.to(device=self.device, dtype=torch.float32)
                    for key, value in load_file(str(ema_path)).items()
                    if key in self.ema
                }
            else:
                self.ema = {
                    name: parameter.detach().clone().float()
                    for name, parameter in self.model.named_parameters()
                }
        self._set_rng_state(
            torch.load(paths["rng"], map_location="cpu", weights_only=True)
        )
        scheduler_state = torch.load(
            paths["scheduler"], map_location="cpu", weights_only=True
        )
        state = json.loads(paths["state"].read_text())

        self.global_step = state.get("global_step", 0)
        self.loss_ema = state.get("loss_ema")
        self.run_id = state.get("wandb_run_id")
        default_best = float("-inf") if self.select_higher_is_better else float("inf")
        best_val = state.get("best_val", default_best)
        if state.get("select_metric") != self.select_metric:
            best_val = default_best

        saved_total = state.get("total_steps", total_steps)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, self._lr_lambda(total_steps)
        )
        self.optimizer.load_state_dict(
            torch.load(paths["optimizer"], map_location="cpu", weights_only=True)
        )
        if saved_total == total_steps:
            self.scheduler.load_state_dict(scheduler_state)
        else:
            print(
                f"schedule rebuilt for {total_steps} steps, the checkpoint was built for "
                f"{saved_total}; resuming at step {self.global_step} of the new plan"
            )
            self.scheduler.last_epoch = self.global_step - 1
            schedule = self._lr_lambda(total_steps)
            for group, base in zip(
                self.optimizer.param_groups, self.scheduler.base_lrs
            ):
                group["lr"] = base * schedule(self.global_step)

        start_epoch = state["epoch"]
        start_step = state["step_in_epoch"]
        if start_step >= steps_per_epoch:
            start_epoch += 1
            start_step = 0

        print(
            f"resumed {resume} at epoch {start_epoch} step {start_step} "
            f"global step {self.global_step} best val {best_val:.4f}"
        )
        return start_epoch, start_step, best_val, total_steps

    @torch.no_grad()
    def evaluate(self, dataset: HumanCOINDataset) -> dict:
        loader = self._loader(dataset, epoch=0, shuffle=False)

        was_training = self.model.training
        self.model.eval()

        totals = {
            "mse": 0.0,
            "mae": 0.0,
            "prediction_std": 0.0,
            "target_std": 0.0,
            "correlation": 0.0,
        }
        seen = 0
        smooth_velocity_total = 0.0
        smooth_acceleration_total = 0.0
        bucket_loss = torch.zeros(self.num_buckets)
        bucket_count = torch.zeros(self.num_buckets)

        for signals, motion, context, history, _ in loader:
            signals = signals.to(self.device, dtype=torch.float32)
            motion = motion.to(self.device, dtype=torch.float32)
            context = context.to(self.device, dtype=torch.float32)
            history = history.to(self.device)
            full = torch.cat([context, motion], dim=1)
            times, noise = self._sample_levels(full, history)

            with self._autocast():
                prediction, velocity = self.model(
                    eeg_signals=signals, motion=full, t=times, noise=noise
                )

            smooth_velocity, smooth_acceleration = self._smoothness(
                prediction, full, noise, times
            )
            stats = self._statistics(
                prediction[:, self.context_tokens :],
                velocity[:, self.context_tokens :],
                times[:, self.context_tokens :],
            )
            batch = signals.shape[0]
            smooth_velocity_total += smooth_velocity.item() * batch
            smooth_acceleration_total += smooth_acceleration.item() * batch
            for key in totals:
                totals[key] += stats[key] * batch
            bucket_loss.index_add_(0, stats["buckets"], stats["per_sample"])
            bucket_count.index_add_(
                0,
                stats["buckets"],
                torch.ones_like(stats["per_sample"]),
            )
            seen += batch

        if was_training:
            self.model.train()

        metrics = {f"val/{key}": value / seen for key, value in totals.items()}
        metrics["val/loss"] = metrics.pop("val/mse")
        metrics["val/smooth_velocity"] = smooth_velocity_total / seen
        metrics["val/smooth_acceleration"] = smooth_acceleration_total / seen
        for bucket in range(self.num_buckets):
            if bucket_count[bucket] > 0:
                metrics[f"val/loss_t_b{bucket:02d}"] = (
                    bucket_loss[bucket] / bucket_count[bucket]
                ).item()
        return metrics

    @torch.no_grad()
    def sample_quality(self, val_dataset) -> dict:
        """Score what the sampler produces on held-out windows.

        The model runs in eval mode for `sample_draws` independent draws of the
        same `sample_windows` windows, all in the scaled target space: an error of
        1.0 is one target standard deviation, so these are comparable with the
        loss on the same axis.
        """
        if self.args.sample_windows <= 0 or self.args.sample_draws <= 0:
            return {}

        generator = torch.Generator().manual_seed(self.args.seed)
        count = min(self.args.sample_windows, len(val_dataset))
        picked = torch.randperm(len(val_dataset), generator=generator)[:count].tolist()

        signals = torch.stack([val_dataset[i][0] for i in picked])
        targets = torch.stack([val_dataset[i][1] for i in picked])
        contexts = torch.stack([val_dataset[i][2] for i in picked])
        histories = torch.stack([val_dataset[i][3] for i in picked])
        signals = signals.to(self.device, dtype=torch.float32)
        targets = targets.to(self.device, dtype=torch.float32)
        contexts = contexts.to(self.device, dtype=torch.float32)

        available = torch.arange(self.context_tokens)[None, :] >= (
            self.context_tokens - histories[:, None]
        )
        contexts = torch.where(
            available.unsqueeze(-1).to(self.device),
            contexts,
            torch.randn_like(contexts),
        )

        was_training = self.model.training
        self.model.eval()
        started = time.time()
        draws = torch.stack(
            [
                self.model.sample(
                    signals,
                    context=contexts,
                    context_mask=available,
                    steps=self.args.sampling_steps,
                )  # pyright: ignore[reportCallIssue]
                for _ in range(self.args.sample_draws)
            ]
        )
        if was_training:
            self.model.train()

        draws = draws[:, :, self.context_tokens :]

        channels = targets.shape[-1]
        error = (draws - targets).square().mean(dim=(2, 3))  # (draws, windows)
        best = error.min(dim=0).values.mean()
        mean_draw = error.mean()

        generated = draws.reshape(-1, channels)
        reference = targets.reshape(-1, channels)
        levels = torch.linspace(0.0, 1.0, 51, device=targets.device)
        w1 = (
            (
                torch.quantile(generated, levels, dim=0)
                - torch.quantile(reference, levels, dim=0)
            )
            .abs()
            .mean()
        )

        spread = draws.std(dim=0, unbiased=False).mean()
        target_std = targets.std(unbiased=False)

        generated_acceleration = (
            (draws[:, :, 2:] - 2.0 * draws[:, :, 1:-1] + draws[:, :, :-2])
            .square()
            .mean()
        )
        reference_acceleration = (
            (targets[:, 2:] - 2.0 * targets[:, 1:-1] + targets[:, :-2]).square().mean()
        )

        groups = (
            ("chest", slice(0, 6)),
            ("left_pos", slice(6, 9)),
            ("left_rot", slice(9, 15)),
            ("right_pos", slice(15, 18)),
            ("right_rot", slice(18, 24)),
        )
        averaged = draws.mean(dim=0)
        static = targets.mean(dim=1, keepdim=True).expand_as(targets)
        scores = {}
        for name, columns in groups:
            predicted = averaged[..., columns]
            truth = targets[..., columns]
            variance = (truth - truth.mean()).square().mean().clamp_min(1e-12)
            scores[f"sample/r2_{name}"] = (
                1.0 - (predicted - truth).square().mean() / variance
            ).item()
            scores[f"sample/static_r2_{name}"] = (
                1.0 - (static[..., columns] - truth).square().mean() / variance
            ).item()
        scores["sample/r2_mean"] = (
            torch.tensor([scores[f"sample/r2_{name}"] for name, _ in groups])
            .mean()
            .item()
        )

        return {
            "sample/best_of_k_mse": best.item(),
            "sample/draw_mse": mean_draw.item(),
            "sample/mode_gain": (best / mean_draw.clamp_min(1e-9)).item(),
            "sample/dispersion": (spread / target_std.clamp_min(1e-9)).item(),
            "sample/w1": w1.item(),
            "sample/acceleration_ratio": (
                generated_acceleration / reference_acceleration.clamp_min(1e-12)
            ).item(),
            "sample/mean_bias": (generated.mean(dim=0) - reference.mean(dim=0))
            .abs()
            .mean()
            .item(),
            "sample/final_step_mse": (draws[0][:, -1] - targets[:, -1])
            .square()
            .mean()
            .item(),
            **scores,
            "sample/seconds": time.time() - started,
        }

    @torch.no_grad()
    def rolled_quality(self, val_dataset) -> dict:
        if self.args.roll_episodes <= 0 or self.args.roll_windows <= 1:
            return {}

        groups: dict[str, list[int]] = {}
        for index in range(len(val_dataset)):
            groups.setdefault(val_dataset.record(index)["episode"], []).append(index)
        picked = [
            indexes[: self.args.roll_windows]
            for _, indexes in sorted(groups.items())
            if len(indexes) >= self.args.roll_windows
        ][: self.args.roll_episodes]
        if not picked:
            return {}

        was_training = self.model.training
        self.model.eval()
        started = time.time()
        held = self.context_tokens
        keep = int(round(self.args.sampling_stride_sec * self.args.motion_rate))

        predicted, truth = [], []
        produced = None
        for step in range(self.args.roll_windows):
            signals = torch.stack(
                [val_dataset[indexes[step]][0] for indexes in picked]
            ).to(self.device, dtype=torch.float32)
            truth.append(
                torch.stack(
                    [val_dataset[indexes[step]][1][:keep] for indexes in picked]
                )
            )

            if produced is None:
                context = None
                context_mask = None
            else:
                tail = produced[:, -held:]
                missing = held - tail.shape[1]
                if missing > 0:
                    filler = torch.randn(
                        tail.shape[0],
                        missing,
                        tail.shape[2],
                        device=tail.device,
                        dtype=tail.dtype,
                    )
                    context = torch.cat([filler, tail], dim=1)
                    context_mask = torch.zeros(
                        tail.shape[0], held, dtype=torch.bool, device=tail.device
                    )
                    context_mask[:, missing:] = True
                else:
                    context = tail
                    context_mask = None

            draws = torch.stack(
                [
                    self.model.sample(
                        signals,
                        context=context,
                        context_mask=context_mask,
                        steps=self.args.sampling_steps,
                    )  # pyright: ignore[reportCallIssue]
                    for _ in range(self.args.roll_draws)
                ]
            )
            generated = draws.mean(dim=0)[:, held : held + keep]
            predicted.append(generated)
            produced = (
                generated
                if produced is None
                else torch.cat([produced, generated], dim=1)
            )
        if was_training:
            self.model.train()

        predicted = torch.stack(predicted)
        truth = torch.stack(truth).to(self.device, dtype=torch.float32)
        slices = (
            ("chest", slice(0, 6)),
            ("left_pos", slice(6, 9)),
            ("left_rot", slice(9, 15)),
            ("right_pos", slice(15, 18)),
            ("right_rot", slice(18, 24)),
        )
        scores = {}
        for name, columns in slices:
            continuation = slice(1, None)
            scores[f"roll/r2_{name}"] = self._r2(
                predicted[continuation][..., columns], truth[continuation][..., columns]
            )
            scores[f"roll/r2_cold_{name}"] = self._r2(
                predicted[0][..., columns], truth[0][..., columns]
            )
        scores["roll/r2_mean"] = sum(
            scores[f"roll/r2_{name}"] for name, _ in slices
        ) / len(slices)
        scores["roll/r2_cold"] = sum(
            scores[f"roll/r2_cold_{name}"] for name, _ in slices
        ) / len(slices)
        scores["roll/static_r2_mean"] = sum(
            self._r2_static(truth[1:, :, :, columns], truth[1:, :, :, columns])
            for _, columns in slices
        ) / len(slices)
        scores["roll/seconds"] = time.time() - started
        return scores

    @staticmethod
    def _r2(predicted: torch.Tensor, truth: torch.Tensor) -> float:
        variance = (truth - truth.mean()).square().mean().clamp_min(1e-12)
        return (1.0 - (predicted - truth).square().mean() / variance).item()

    def _r2_static(self, targets: torch.Tensor, truth: torch.Tensor) -> float:
        return self._r2(targets.mean(dim=2, keepdim=True).expand_as(truth), truth)

    def _init_wandb(self) -> None:
        if not self.log_wandb:
            return

        assert wandb is not None
        wandb.init(
            project=self.args.wandb_project,
            name=self.args.wandb_run_name or None,
            id=self.run_id,
            resume="allow" if self.run_id else None,
            config={
                **asdict(self.args),
                "parameters": sum(p.numel() for p in self.model.parameters()),
            },
        )
        self.run_id = wandb.run.id if wandb.run is not None else None

    def _log(self, metrics: dict) -> None:
        if not self.log_wandb:
            return
        assert wandb is not None
        wandb.log(metrics, step=self.global_step)

    def train(
        self,
        trian_dataset: HumanCOINDataset,
        val_dataset: HumanCOINDataset | None = None,
    ):
        steps_per_epoch = math.ceil(len(trian_dataset) / self.batch_size)
        total_steps = self.epochs * steps_per_epoch
        start_epoch, start_step = 1, 0
        best_val = float("-inf") if self.select_higher_is_better else float("inf")

        if self.args.resume:
            start_epoch, start_step, best_val, total_steps = self._load(
                total_steps, steps_per_epoch
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, self._lr_lambda(total_steps)
            )

        self._init_wandb()
        self.model.train()

        for epoch in range(start_epoch, self.epochs + 1):
            loader = self._loader(trian_dataset, epoch=epoch, shuffle=True)
            skip = start_step if epoch == start_epoch else 0

            running, seen, started = 0.0, 0, time.time()
            running_smooth_velocity, running_smooth_acceleration = 0.0, 0.0
            bucket_loss = torch.zeros(self.num_buckets)
            bucket_count = torch.zeros(self.num_buckets)
            bar = tqdm(
                total=steps_per_epoch,
                initial=skip,
                desc=f"epoch {epoch}/{self.epochs}",
                unit="step",
                dynamic_ncols=True,
                leave=False,
            )

            for step_in_epoch, (eeg, motion, context, history, _) in enumerate(
                itertools.islice(loader, skip, None), start=skip + 1
            ):
                eeg = eeg.to(self.device, dtype=torch.float32)  # B, C, T
                motion = motion.to(self.device, dtype=torch.float32)  # B, T, C
                context = context.to(self.device, dtype=torch.float32)  # B, K, C
                history = history.to(self.device)
                full = torch.cat([context, motion], dim=1)
                times, noise = self._sample_levels(full, history)

                with self._autocast():
                    prediction, velocity = self.model(
                        eeg_signals=eeg, motion=full, t=times, noise=noise
                    )
                    error = (
                        prediction[:, self.context_tokens :]
                        - velocity[:, self.context_tokens :]
                    ).square()
                    data_loss = error.mean()

                smooth_velocity, smooth_acceleration = self._smoothness(
                    prediction, full, noise, times
                )
                stats = self._statistics(
                    prediction[:, self.context_tokens :],
                    velocity[:, self.context_tokens :],
                    times[:, self.context_tokens :],
                )
                smooth_loss = self._smooth_loss(
                    smooth_velocity, smooth_acceleration, data_loss
                )
                loss = data_loss + smooth_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip
                )
                self.optimizer.step()
                self.scheduler.step()
                self.global_step += 1
                self._update_ema()
                batch = eeg.shape[0]
                running += data_loss.item() * batch
                running_smooth_velocity += smooth_velocity.item() * batch
                running_smooth_acceleration += smooth_acceleration.item() * batch
                seen += batch

                bucket_loss.index_add_(0, stats["buckets"], stats["per_sample"])
                bucket_count.index_add_(
                    0,
                    stats["buckets"],
                    torch.ones_like(stats["per_sample"]),
                )

                self.loss_ema = (
                    data_loss.item()
                    if self.loss_ema is None
                    else 0.99 * self.loss_ema + 0.01 * data_loss.item()
                )

                bar.update(1)

                if self.global_step % self.log_every == 0:
                    elapsed = time.time() - started
                    metrics = {
                        "train/loss": loss.item(),
                        "train/loss_data": data_loss.item(),
                        "train/loss_ema": self.loss_ema,
                        "train/smooth_velocity": smooth_velocity.item(),
                        "train/smooth_acceleration": smooth_acceleration.item(),
                        "train/loss_smooth": smooth_loss.item(),
                        "train/smooth_share": smooth_loss.item()
                        / max(1e-9, loss.item()),
                        "train/lr": self.scheduler.get_last_lr()[0],
                        "train/grad_norm": grad_norm.item(),
                        "train/grad_clipped": float(grad_norm.item() > self.grad_clip),
                        # "train/mse_acc": stats["mse_acc"],
                        # "train/mse_gyro": stats["mse_gyro"],
                        "train/prediction_std": stats["prediction_std"],
                        "train/target_std": stats["target_std"],
                        "train/correlation": stats["correlation"],
                        "train/t_mean": stats["t_mean"],
                        "train/t_std": stats["t_std"],
                        "train/step_in_epoch": step_in_epoch,
                        "train/epoch": epoch,
                        "train/samples_per_sec": seen / max(1e-9, elapsed),
                    }

                    self._log(metrics)
                    bar.set_postfix(
                        {
                            "loss": f"{data_loss.item():.4f}",
                            "smooth": f"{smooth_loss.item():.4f}",
                            "share": f"{smooth_loss.item() / max(1e-9, loss.item()):.2f}",
                            "ema": f"{self.loss_ema:.4f}",
                            "lr": f"{self.scheduler.get_last_lr()[0]:.2e}",
                            "grad": f"{grad_norm.item():.2f}",
                        },
                        refresh=True,
                    )

                if self.save_every > 0 and self.global_step % self.save_every == 0:
                    self._save(
                        "last.safetensors", epoch, step_in_epoch, best_val, total_steps
                    )

            bar.close()
            elapsed = time.time() - started
            summary = {
                "epoch/train_loss": running / seen,
                "epoch/smooth_velocity": running_smooth_velocity / seen,
                "epoch/smooth_acceleration": running_smooth_acceleration / seen,
                "epoch/time_s": elapsed,
                "epoch/index": epoch,
            }
            for bucket in range(self.num_buckets):
                if bucket_count[bucket] > 0:
                    summary[f"train/loss_t_b{bucket:02d}"] = (
                        bucket_loss[bucket] / bucket_count[bucket]
                    ).item()
            print(f"epoch {epoch}  train loss {running / seen:.4f}  ({elapsed:.0f}s)")
            print(
                f"  smoothness  velocity {running_smooth_velocity / seen:.5f}  "
                f"acceleration {running_smooth_acceleration / seen:.5f}"
            )
            print(
                "  t-buckets low→high t: "
                + "  ".join(
                    f"{summary[f'train/loss_t_b{b:02d}']:.3f}"
                    for b in range(self.num_buckets)
                    if f"train/loss_t_b{b:02d}" in summary
                )
            )

            if val_dataset is not None and epoch % self.val_every == 0:
                with self._ema_weights():
                    metrics = self.evaluate(val_dataset)
                summary.update(metrics)
                val_loss = metrics["val/loss"]
                val_mae = metrics["val/mae"]
                print(f"epoch {epoch}  val loss {val_loss:.4f}  val mae {val_mae:.4f}")

            if (
                val_dataset is not None
                and self.args.sample_every > 0
                and epoch % self.args.sample_every == 0
            ):
                with self._ema_weights():
                    quality = self.sample_quality(val_dataset)
                if quality:
                    summary.update(quality)
                    print(
                        f"epoch {epoch}  sample best-of-{self.args.sample_draws} "
                        f"{quality['sample/best_of_k_mse']:.4f}  dispersion "
                        f"{quality['sample/dispersion']:.2f}  w1 "
                        f"{quality['sample/w1']:.3f}  accel "
                        f"x{quality['sample/acceleration_ratio']:.1f}  "
                        f"({quality['sample/seconds']:.1f}s)"
                    )
                    cells = "  ".join(
                        f"{name} {quality['sample/r2_' + name]:+.2f} "
                        f"(static {quality['sample/static_r2_' + name]:+.2f})"
                        for name in (
                            "chest",
                            "left_pos",
                            "left_rot",
                            "right_pos",
                            "right_rot",
                        )
                    )
                    print(f"  r2  {cells}  mean {quality['sample/r2_mean']:+.2f}")

                with self._ema_weights():
                    rolled = self.rolled_quality(val_dataset)
                if rolled:
                    summary.update(rolled)
                    cells = "  ".join(
                        f"{name} {rolled['roll/r2_' + name]:+.2f}"
                        for name in (
                            "chest",
                            "left_pos",
                            "left_rot",
                            "right_pos",
                            "right_rot",
                        )
                    )
                    print(
                        f"epoch {epoch}  rolled  continuation "
                        f"{rolled['roll/r2_mean']:+.2f}  cold "
                        f"{rolled['roll/r2_cold']:+.2f}  static "
                        f"{rolled['roll/static_r2_mean']:+.2f}  "
                        f"({rolled['roll/seconds']:.1f}s)"
                    )
                    print(f"  rolled r2  {cells}")

            if "val/loss" in summary:
                metric_name = self.select_metric
                candidate = summary.get(metric_name)
                if candidate is None:
                    metric_name = "val/loss"
                    candidate = summary["val/loss"]
                higher_is_better = self._higher_is_better(metric_name)
                improved = (
                    candidate > best_val if higher_is_better else candidate < best_val
                )
                if improved:
                    best_val = candidate
                    self._save(
                        "best.safetensors",
                        epoch,
                        steps_per_epoch,
                        best_val,
                        total_steps,
                    )
                print(
                    f"epoch {epoch}  select {metric_name} {candidate:+.4f}  "
                    f"best {best_val:+.4f}"
                )

            self._log(summary)
            self._save(
                "last.safetensors", epoch, steps_per_epoch, best_val, total_steps
            )

        if self.log_wandb and wandb is not None:
            wandb.finish()

        return best_val
