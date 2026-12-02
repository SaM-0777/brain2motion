#!/usr/bin/env python3
"""Measure how much information an EEG window carries about the IMU delta.

Nothing here trains the diffusion model. The script answers one question
before any architecture work: is there a relationship between the EEG over a
1 s window and the motion of the four IMU units over the same or a nearby
second?

Five probes, each scored against an honest constant baseline (the training
mean of the fold):

    waveform        the (200, 24) delta itself, time-compressed to (20, 24)
    energy_scalar   how much motion happened in the window, one number
    energy_channels the same, one number per IMU channel
    lag_sweep       energy_scalar at a range of time offsets (+/- seconds),
                    which shows whether the EEG leads or follows the motion
    activity        the 27-way activity label from the manifest

Two models are fitted for every probe except the sweep: a linear ridge and a
small MLP, because a linear model cannot rule out a nonlinear relationship.

Validation is grouped by segment: a whole segment is either train or test, so
the score cannot come from neighbouring windows being nearly identical. A
permutation control re-scores the fitted model on shuffled test features; if
the pipeline is sound, that control lands at or below zero.

Every subject folder under --root that has a manifest.json is used, so the
script follows whatever P000* directories are present.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain2motion.data import (  # noqa: E402
    EEG_HZ,
    build_index,
    find_subjects,
    get_window,
    load_segment,
)

BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
HORIZON = 1.0
STRIDE = 1.0
WAVE_STEP = 10  # keep every 10th sample of the target -> (20, 24)


# --------------------------------------------------------------------------- #
# features and targets
# --------------------------------------------------------------------------- #
def band_features(eeg: np.ndarray, fs: float = EEG_HZ) -> np.ndarray:
    """Log band power per channel (32 x 6 = 192 features) for one window."""
    x = eeg - eeg.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(x, axis=1)) ** 2
    freqs = np.fft.rfftfreq(x.shape[1], 1.0 / fs)
    out = [
        np.log(power[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) + 1e-12)
        for lo, hi in BANDS
    ]
    out.append(np.log(power.sum(axis=1) + 1e-12))
    return np.concatenate(out).astype(np.float32)


@dataclass
class Window:
    features: np.ndarray
    wave: np.ndarray  # (20 * 24,)
    energy_scalar: float
    energy_channels: np.ndarray  # (24,)
    segment_id: str
    label: int


def collect_windows(
    root: Path, subject: str, limit_segments: int | None = None
) -> tuple[list[Window], dict]:
    """Cut every usable window of one subject, in memory as features only."""
    index = build_index(root, subjects=[subject], horizon=HORIZON, stride=STRIDE)

    by_dir: dict[Path, list[dict]] = {}
    for record in index:
        by_dir.setdefault(record["dir"], []).append(record)

    windows: list[Window] = []
    rates: list[float] = []
    segments: list[str] = []

    for seg_dir, records in sorted(by_dir.items(), key=lambda kv: str(kv[0])):
        if limit_segments is not None and len(segments) >= limit_segments:
            break
        meta, eeg, imu = load_segment(seg_dir)
        segments.append(records[0]["segment_id"])

        for device, (values, delta) in imu.items():
            if len(values) > 1:
                rates.append(len(values) / max(meta["duration_sec"], 1e-9))

        n = int(round(HORIZON * EEG_HZ))
        for record in records:
            out = get_window(eeg, imu, record["start"], n)
            if out is None:
                continue
            x, y = out
            windows.append(
                Window(
                    features=band_features(x),
                    wave=y[::WAVE_STEP].reshape(-1).astype(np.float32),
                    energy_scalar=float(np.sqrt((y**2).mean())),
                    energy_channels=np.sqrt((y**2).mean(axis=0)).astype(np.float32),
                    segment_id=record["segment_id"],
                    label=record["label"],
                )
            )

    info = {
        "subject": subject,
        "segments": len(segments),
        "windows": len(windows),
        "imu_hz_median": float(np.median(rates)) if rates else float("nan"),
    }
    return windows, info


def energy_at_lags(
    root: Path, subject: str, lags: list[float], limit_segments: int | None = None
) -> tuple[np.ndarray, list[str], list[int]]:
    """Motion energy of the window starting `lag` seconds later, per lag."""
    index = build_index(root, subjects=[subject], horizon=HORIZON, stride=STRIDE)
    by_dir: dict[Path, list[dict]] = {}
    for record in index:
        by_dir.setdefault(record["dir"], []).append(record)

    rows, segment_ids, labels = [], [], []
    n = int(round(HORIZON * EEG_HZ))
    used = 0

    for seg_dir, records in sorted(by_dir.items(), key=lambda kv: str(kv[0])):
        if limit_segments is not None and used >= limit_segments:
            break
        _, eeg, imu = load_segment(seg_dir)
        used += 1
        for record in records:
            values = []
            for lag in lags:
                out = get_window(eeg, imu, record["start"] + lag, n)
                values.append(np.nan if out is None else float(np.sqrt((out[1] ** 2).mean())))
            rows.append(values)
            segment_ids.append(record["segment_id"])
            labels.append(record["label"])

    return np.asarray(rows, dtype=np.float64), segment_ids, labels


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float):
    mean, std = x.mean(0), x.std(0) + 1e-8
    xz = (x - mean) / std
    gram = xz.T @ xz + lam * np.eye(xz.shape[1])
    coef = np.linalg.solve(gram, xz.T @ (y - y.mean(0)))
    return mean, std, coef, y.mean(0)


def ridge_predict(model, x: np.ndarray) -> np.ndarray:
    mean, std, coef, y_mean = model
    return ((x - mean) / std) @ coef + y_mean


class MLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def mlp_fit(
    x: np.ndarray,
    y: np.ndarray,
    groups: list[str] | None = None,
    seed: int = 0,
    epochs: int = 300,
    classification: bool = False,
    n_classes: int | None = None,
    patience: int = 40,
) -> tuple[nn.Module, np.ndarray, np.ndarray]:
    """Small MLP with early stopping on a held-out set of *segments*."""
    mean, std = x.mean(0), x.std(0) + 1e-8
    xz = torch.from_numpy(((x - mean) / std).astype(np.float32))
    d_out = (n_classes or int(y.max()) + 1) if classification else y.shape[1]
    model = MLP(xz.shape[1], d_out)
    torch.manual_seed(seed)

    if classification:
        target = torch.from_numpy(y.astype(np.int64))
        loss_fn = nn.CrossEntropyLoss()
        y_mean = y_std = None
    else:
        y_mean, y_std = y.mean(0), y.std(0) + 1e-8
        target = torch.from_numpy(((y - y_mean) / y_std).astype(np.float32))
        loss_fn = nn.MSELoss()

    holdout = np.zeros(len(x), dtype=bool)
    if groups is not None:
        unique = sorted(set(groups))
        if len(unique) >= 3:
            rng = np.random.default_rng(seed)
            picked = set(rng.permutation(unique)[: max(1, len(unique) // 5)])
            holdout = np.array([g in picked for g in groups])

    fit_idx = np.flatnonzero(~holdout) if holdout.any() else np.arange(len(x))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    batch = min(256, len(fit_idx))
    best_state, best_loss, waited = None, float("inf"), 0

    for _ in range(epochs):
        model.train()
        order = torch.from_numpy(np.random.default_rng().permutation(fit_idx))
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            opt.zero_grad()
            loss = loss_fn(model(xz[idx]), target[idx])
            loss.backward()
            opt.step()

        if not holdout.any():
            continue
        model.eval()
        with torch.no_grad():
            held = torch.from_numpy(np.flatnonzero(holdout))
            val = float(loss_fn(model(xz[held]), target[held]))
        if val < best_loss - 1e-6:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_loss, waited = val, 0
        else:
            waited += 1
            if waited >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, mean, std


@torch.no_grad()
def mlp_predict(model, mean, std, x: np.ndarray, y_mean=None, y_std=None):
    xz = torch.from_numpy(((x - mean) / std).astype(np.float32))
    out = model(xz).numpy()
    if y_mean is not None:
        out = out * y_std + y_mean
    return out


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def group_folds(segment_ids: list[str], k: int, seed: int = 0) -> list[np.ndarray]:
    unique = sorted(set(segment_ids))
    if len(unique) < k:
        k = max(2, len(unique))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    folds = [[] for _ in range(k)]
    for position, seg in enumerate(order):
        folds[position % k].append(unique[seg])
    segments = np.asarray(segment_ids)
    return [np.isin(segments, fold) for fold in folds]


def r2_against(y_true: np.ndarray, y_pred: np.ndarray, constant: np.ndarray) -> float:
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - constant) ** 2).sum()
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def mean_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.reshape(len(y_true), -1)
    y_pred = y_pred.reshape(len(y_pred), -1)
    scores = []
    for column in range(y_true.shape[1]):
        a, b = y_true[:, column], y_pred[:, column]
        if a.std() < 1e-9 or b.std() < 1e-9:
            continue
        scores.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(scores)) if scores else 0.0


def pca_probe(
    x: np.ndarray,
    y: np.ndarray,
    segment_ids: list[str],
    ks: tuple[int, ...] = (1, 3, 5, 10),
    folds: int = 5,
    seed: int = 0,
) -> dict:
    """How predictable is the motion's leading variance? PCA fitted per fold."""
    collected = {k: {"r2": [], "r": []} for k in ks}
    explained = {k: [] for k in ks}

    for mask in group_folds(segment_ids, folds, seed):
        train, test = ~mask, mask
        if train.sum() == 0 or test.sum() == 0:
            continue
        ytr = y[train].astype(np.float64)
        yte = y[test].astype(np.float64)
        centre = ytr.mean(0)
        _, singular, vt = np.linalg.svd(ytr - centre, full_matrices=False)
        total = float((singular**2).sum())

        for k in ks:
            basis = vt[:k].T
            ztr, zte = (ytr - centre) @ basis, (yte - centre) @ basis
            model = ridge_fit(x[train], ztr, 100.0)
            pred = ridge_predict(model, x[test])
            collected[k]["r2"].append(r2_against(zte, pred, np.zeros_like(zte)))
            collected[k]["r"].append(mean_pearson(zte, pred))
            explained[k].append(float((singular[:k] ** 2).sum() / max(total, 1e-12)))

    return {
        k: (
            float(np.mean(collected[k]["r2"])),
            float(np.mean(collected[k]["r"])),
            float(np.mean(explained[k])),
        )
        for k in ks
    }


def cross_validate(
    x: np.ndarray,
    y: np.ndarray,
    segment_ids: list[str],
    kind: str,
    folds: int,
    seed: int = 0,
) -> dict:
    """Out-of-fold R^2 against the training mean, for ridge and MLP."""
    preds_ridge = np.zeros(
        (len(y), int(y.max()) + 1) if kind == "label" else y.shape, dtype=np.float64
    )
    preds_mlp = np.zeros(
        (len(y), int(y.max()) + 1) if kind == "label" else y.shape, dtype=np.float64
    )
    constants = np.zeros_like(preds_ridge, dtype=np.float64)

    for mask in group_folds(segment_ids, folds, seed):
        train, test = ~mask, mask
        if train.sum() == 0 or test.sum() == 0:
            continue
        xtr = x[train]
        ytr = y[train].astype(np.float64)
        y_mlp = y[train]
        if kind == "label":
            ytr = np.eye(preds_ridge.shape[1])[y[train].astype(np.int64)]
        xte = x[test]

        best_lam, best_mse = None, np.inf
        inner = group_folds([s for s, m in zip(segment_ids, train) if m], 2, seed + 1)
        for lam in (1.0, 10.0, 100.0, 1e3, 1e4):
            errors = []
            for inner_mask in inner:
                itr, ite = ~inner_mask, inner_mask
                if itr.sum() == 0 or ite.sum() == 0:
                    continue
                model = ridge_fit(xtr[itr], ytr[itr], lam)
                errors.append(((ridge_predict(model, xtr[ite]) - ytr[ite]) ** 2).mean())
            score = float(np.mean(errors)) if errors else np.inf
            if score < best_mse:
                best_lam, best_mse = lam, score
        model = ridge_fit(xtr, ytr, best_lam or 1e4)
        preds_ridge[test] = ridge_predict(model, xte)
        constants[test] = model[3]

        net, mean, std = mlp_fit(
            xtr,
            y_mlp,
            groups=[s for s, m in zip(segment_ids, train) if m],
            seed=seed,
            classification=kind == "label",
            n_classes=preds_ridge.shape[1] if kind == "label" else None,
        )
        if kind == "label":
            preds_mlp[test] = mlp_predict(net, mean, std, xte)
        else:
            preds_mlp[test] = mlp_predict(net, mean, std, xte, ytr.mean(0), ytr.std(0) + 1e-8)

    if kind == "label":
        truth = y.astype(np.int64)
        majority = np.bincount(truth).argmax()
        return {
            "ridge_accuracy": float((preds_ridge.argmax(1) == truth).mean()),
            "mlp_accuracy": float((preds_mlp.argmax(1) == truth).mean()),
            "majority_accuracy": float((truth == majority).mean()),
            "chance": 1.0 / len(np.unique(truth)),
        }

    rng = np.random.default_rng(seed)
    shuffled = x.copy()
    shuffled_ridge = np.zeros_like(y, dtype=np.float64)
    for mask in group_folds(segment_ids, folds, seed):
        train, test = ~mask, mask
        if train.sum() == 0 or test.sum() == 0:
            continue
        model = ridge_fit(x[train], y[train].astype(np.float64), 1e4)
        shuffled[test] = x[test][rng.permutation(test.sum())]
        shuffled_ridge[test] = ridge_predict(model, shuffled[test])

    return {
        "ridge_r2": r2_against(y.astype(np.float64), preds_ridge, constants),
        "ridge_r": mean_pearson(y, preds_ridge),
        "mlp_r2": r2_against(y.astype(np.float64), preds_mlp, constants),
        "mlp_r": mean_pearson(y, preds_mlp),
        "permuted_r2": r2_against(y.astype(np.float64), shuffled_ridge, constants),
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--limit-segments", type=int, default=None)
    parser.add_argument(
        "--lags",
        type=float,
        nargs="*",
        default=[-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0],
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    subject_dirs = find_subjects(args.root)
    subjects = [path.name for path in subject_dirs]
    if args.subjects:
        subjects = [s for s in subjects if s in set(args.subjects)]
    if not subjects:
        raise SystemExit(f"no subject folders with a manifest.json under {args.root}")

    print(f"root      {args.root.resolve()}")
    print(f"subjects  {', '.join(subjects)}")
    rows = []
    started = time.time()

    for subject in subjects:
        windows, info = collect_windows(args.root, subject, args.limit_segments)
        if not windows:
            print(f"\n{subject}: no usable windows, skipped")
            continue

        print(
            f"\n{subject}  {info['windows']} windows / {info['segments']} segments"
            f"  |  IMU {info['imu_hz_median']:.1f} Hz"
        )
        if info["imu_hz_median"] < 100:
            print("  warning: this subject's IMU is far below 200 Hz; its targets are")
            print("           linearly interpolated on the 200 Hz grid and carry less detail")

        x = np.stack([w.features for w in windows])
        segment_ids = [w.segment_id for w in windows]

        probes = {
            "waveform": np.stack([w.wave for w in windows]),
            "energy_scalar": np.asarray([[w.energy_scalar] for w in windows]),
            "energy_channels": np.stack([w.energy_channels for w in windows]),
        }

        print(f"  {'probe':22} {'model':6} {'R2 vs constant':>15} {'pearson':>9}")
        for name, target in probes.items():
            scores = cross_validate(x, target, segment_ids, "regression", args.folds, args.seed)
            print(
                f"  {name:22} {'ridge':6} {scores['ridge_r2']:15.3f} {scores['ridge_r']:9.3f}"
            )
            print(
                f"  {'':22} {'mlp':6} {scores['mlp_r2']:15.3f} {scores['mlp_r']:9.3f}"
                f"   permuted {scores['permuted_r2']:+.3f}"
            )
            rows.append(
                {
                    "subject": subject,
                    "probe": name,
                    "kind": "regression",
                    **scores,
                    "windows": len(windows),
                    "segments": info["segments"],
                }
            )

        labels = np.asarray([w.label for w in windows])
        scores = cross_validate(x, labels, segment_ids, "label", args.folds, args.seed)
        print(
            f"  {'activity':22} {'mlp':6} {scores['mlp_accuracy']:15.3f}"
            f"   ridge {scores['ridge_accuracy']:.3f}  majority {scores['majority_accuracy']:.3f}"
            f"  chance {scores['chance']:.3f}"
        )
        rows.append(
            {
                "subject": subject,
                "probe": "activity",
                "kind": "label",
                **scores,
                "windows": len(windows),
                "segments": info["segments"],
            }
        )

        wave = probes["waveform"]
        print("  motion PCA (ridge): how much of the waveform's leading variance is predictable")
        print(f"  {'k':>3} {'variance kept':>14} {'R2':>8} {'pearson':>9}")
        for k, (r2, r, kept) in pca_probe(x, wave, segment_ids, (1, 3, 5, 10), args.folds, args.seed).items():
            print(f"  {k:3d} {100 * kept:13.1f}% {r2:8.3f} {r:9.3f}")
            rows.append(
                {
                    "subject": subject,
                    "probe": f"pca_{k}",
                    "kind": "pca",
                    "ridge_r2": r2,
                    "ridge_r": r,
                    "variance_kept": kept,
                    "windows": len(windows),
                    "segments": info["segments"],
                }
            )

        # lag sweep on motion energy, ridge only
        energy, lag_segments, _ = energy_at_lags(
            args.root, subject, args.lags, args.limit_segments
        )
        keep = np.isfinite(energy).all(axis=1)
        print(f"  lag sweep on motion energy (ridge, {keep.sum()} window pairs)")
        print(f"  {'lag (s)':>8} {'R2':>8} {'pearson':>9}")
        for column, lag in enumerate(args.lags):
            target = energy[keep, column : column + 1]
            scores = cross_validate(
                x[keep], target, [s for s, k in zip(lag_segments, keep) if k], "regression",
                args.folds, args.seed,
            )
            print(f"  {lag:8.2f} {scores['ridge_r2']:8.3f} {scores['ridge_r']:9.3f}")
            rows.append(
                {
                    "subject": subject,
                    "probe": f"lag_{lag:+.2f}s",
                    "kind": "lag_sweep",
                    "ridge_r2": scores["ridge_r2"],
                    "ridge_r": scores["ridge_r"],
                    "windows": int(keep.sum()),
                    "segments": info["segments"],
                }
            )

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = args.out / f"eeg_imu_probe_{stamp}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nwrote {path}  ({time.time() - started:.0f}s)")
    print(
        "\nhow to read it: R2 is measured against predicting the training mean of each\n"
        "fold, so 0.000 means 'no better than a constant'. pearson is the correlation\n"
        "between prediction and truth. permuted R2 should be at or below zero: if it\n"
        "is positive, the pipeline is leaking and the other numbers mean nothing."
    )


if __name__ == "__main__":
    main()
