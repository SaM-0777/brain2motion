import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from brain2motion.humancoin.config import Args
from brain2motion.humancoin.data import (
    Y_COLS,
    HumanCOINDataset,
    load_stats,
)
from brain2motion.humancoin.model import Model

GROUPS = {
    "chest": slice(0, 6),
    "wrist_left": slice(6, 9),
    "hand_left": slice(9, 15),
    "wrist_right": slice(15, 18),
    "hand_right": slice(18, 24),
}
METRES = {"wrist_left", "wrist_right"}


def build_args(state_path: Path, device: str, steps: int | None) -> Args:
    state = json.loads(state_path.read_text())
    fields = {field.name for field in dataclasses.fields(Args)}
    saved = {key: value for key, value in state["args"].items() if key in fields}
    saved.update(device=device, dtype="fp32", log_wandb=False)
    if steps:
        saved["sampling_steps"] = steps
    return Args(**saved)


def pick_windows(count: int, available: int) -> list[int]:
    count = min(count, available)
    step = max(1, available // count)
    return [(i * step) % available for i in range(count)]


def report(prediction: torch.Tensor, target: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    prediction = prediction.float().cpu()
    target = target.float().cpu()
    physical = prediction * std + mean
    truth = target * std + mean

    rows = []
    for name, block in GROUPS.items():
        error = (physical[..., block] - truth[..., block]).abs()
        scale = 1000.0 if name in METRES else 1.0
        unit = "mm" if name in METRES else "abs"
        rows.append(
            {
                "group": name,
                "mae": error.mean().item() * scale,
                "p95": torch.quantile(error.flatten(), 0.95).item() * scale,
                "unit": unit,
                "dispersion": (
                    prediction[..., block].std(unbiased=False)
                    / target[..., block].std(unbiased=False).clamp_min(1e-6)
                ).item(),
                "correlation": torch.corrcoef(
                    torch.stack(
                        [prediction[..., block].flatten(), target[..., block].flatten()]
                    )
                )[0, 1].item(),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints-humancoin/last.safetensors"))
    parser.add_argument("--stats", type=Path, default=Path("checkpoints-humancoin/humancoin_target_stats.json"))
    parser.add_argument("--root", type=Path, default=Path("data/HumanCOIN"))
    parser.add_argument("--repo", type=str, default=None)
    parser.add_argument("--windows", type=int, default=32)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    checkpoint = args.checkpoint.expanduser().resolve()
    model_args = build_args(checkpoint.with_suffix(".json"), args.device, args.steps)
    model = Model(model_args)
    model.load_state_dict(load_file(str(checkpoint)))
    model.to(model_args.device).eval()

    stats = load_stats(args.stats)
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    std = torch.tensor(stats["std"], dtype=torch.float32)

    episodes = [name for name in stats["episodes"] if args.repo is None or name.startswith(args.repo)]
    if not episodes:
        raise SystemExit(f"no episode of {args.repo} is in {args.stats}")
    dataset = HumanCOINDataset(
        args.root,
        episodes=episodes,
        window=int(model.num_target_motion_tokens),
        stride=30,
        stats=stats,
    )

    picked = pick_windows(args.windows, len(dataset))
    eeg = torch.stack([dataset[i][0] for i in picked]).to(model_args.device)
    target = torch.stack([dataset[i][1] for i in picked])
    context = torch.stack([dataset[i][2] for i in picked]).to(model_args.device)
    history = torch.stack([dataset[i][3] for i in picked])
    held = int(model.num_context_motion_tokens)
    available = torch.arange(held)[None, :] >= (held - history[:, None])
    context = torch.where(
        available.unsqueeze(-1).to(context.device), context, torch.randn_like(context)
    )

    print(
        f"checkpoint {checkpoint.name} · {len(picked)} windows from {len(set(dataset.episode_ids()))} episode(s)"
        f" · {model_args.sampling_steps} sampling steps · {args.device}"
    )
    print(f"stats fitted on {len(stats['episodes'])} episodes, {stats['rows']} rows")

    torch.manual_seed(args.seed)
    started = time.time()
    draws = []
    for _ in range(args.draws):
        draws.append(
            model.sample(eeg, context=context, context_mask=available.to(eeg.device))
            .float()
            .cpu()[:, held:]
        )
    draws = torch.stack(draws)
    elapsed = time.time() - started

    error = (draws - target).square().mean(dim=(2, 3))
    best = error.min(dim=0).values
    print(
        f"sampling {elapsed:.1f}s · normalized mse draw {error.mean().item():.4f}"
        f" · best-of-{args.draws} {best.mean().item():.4f}"
    )

    rows = report(draws.mean(dim=0), target, mean, std)
    header = f"{'group':<12}{'mae':>10}{'p95':>10}  {'unit':<5}{'disp':>7}{'corr':>8}"
    print(header)
    for row in rows:
        print(
            f"{row['group']:<12}{row['mae']:>10.3f}{row['p95']:>10.3f}  {row['unit']:<5}"
            f"{row['dispersion']:>7.2f}{row['correlation']:>8.3f}"
        )

    baseline = report(torch.zeros_like(target), target, mean, std)
    print("\nzero-motion baseline (predict the training mean):")
    for row in baseline:
        print(
            f"{row['group']:<12}{row['mae']:>10.3f}{row['p95']:>10.3f}  {row['unit']:<5}"
            f"{row['dispersion']:>7.2f}{row['correlation']:>8.3f}"
        )

    if args.control:
        generator = torch.Generator().manual_seed(args.seed + 1)
        shuffled = eeg[torch.randperm(eeg.shape[0], generator=generator)]
        control = (
            model.sample(shuffled, context=context, context_mask=available.to(eeg.device))
            .float()
            .cpu()[:, held:]
        )
        control_error = (control - target).square().mean()
        real_error = (draws[0] - target).square().mean()
        print(
            f"\neeg control: real {real_error.item():.4f} · shuffled {control_error.item():.4f}"
            f" · ratio {control_error.item() / max(real_error.item(), 1e-9):.2f}"
        )
        print("ratio near 1.00 means the sampler ignores the EEG")


if __name__ == "__main__":
    main()
