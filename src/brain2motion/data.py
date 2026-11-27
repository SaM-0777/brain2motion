from pathlib import Path
from collections import OrderedDict
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMU_FILE = "imu_respaced.parquet"

EEG_HZ = 200  # eeg/clean.npy
IMU_FS = 200  # uniform grid the sensors are resampled onto
IMU_ROWS_PER_SEC = 200  # target steps per second
EDGE_GUARD_SEC = 0.15  # skip windows this close to a segment edge
CATEGORY = "task"
CLIP = 6.0  # target values are clipped to +-CLIP after scaling

# the 24 continuous channels that become the target
ACC = ["AccX_g", "AccY_g", "AccZ_g"]
GYR = ["GyroX_dps", "GyroY_dps", "GyroZ_dps"]
FEATURES = ACC + GYR

DEVICES = ["imu_1", "imu_2", "imu_3", "imu_4"]
Y_COLS = [f"{dev}_{f}" for dev in DEVICES for f in FEATURES]  # 24 column names of y


def find_subjects(root):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    return sorted(p.parent for p in root.glob("*/manifest.json"))


def load_segment(seg_dir):
    """meta, eeg (32,N), and {device: (values on a 200 Hz grid, their deltas)}."""
    meta = json.loads((seg_dir / "meta.json").read_text())
    eeg = np.load(seg_dir / "eeg" / "clean.npy")
    table = pd.read_parquet(
        seg_dir / "imu" / IMU_FILE, columns=["device", "ts"] + FEATURES
    )

    t0 = meta["start_ts"]
    grid = np.arange(0.0, meta["duration_sec"], 1.0 / IMU_FS)  # seconds from start_ts

    imu = {}
    for dev, g in table.groupby("device"):
        if dev not in DEVICES:
            continue
        ts = g["ts"].to_numpy(np.float64) - t0
        raw = g[FEATURES].to_numpy(np.float64)
        values = np.stack(
            [np.interp(grid, ts, raw[:, j]) for j in range(len(FEATURES))], axis=1
        )

        delta = np.zeros_like(values)
        delta[1:] = np.diff(values, axis=0)

        imu[dev] = values.astype(np.float32), delta.astype(np.float32)

    return meta, eeg, imu


def build_index(root, subjects=None, segments=None, horizon=1.0, stride=1.0):
    """One record per usable window. Reads only the manifests."""
    horizon = float(horizon)
    stride = float(stride)
    keep_subjects = set(subjects) if subjects else None
    keep_segments = set(segments) if segments else None

    index = []
    for subject_dir in find_subjects(root):
        manifest = json.loads((subject_dir / "manifest.json").read_text())
        if keep_subjects and manifest["subject_id"] not in keep_subjects:
            continue
        for seg in manifest["segments"]:
            if seg.get("category") != CATEGORY:
                continue
            if keep_segments and seg["segment_id"] not in keep_segments:
                continue
            duration = seg["duration_sec"]
            folder = (
                subject_dir
                / "segments"
                / seg["phase"].lower().replace("_", "")
                / seg["segment_id"]
            )
            starts = np.arange(0.0, duration - horizon + 1e-9, stride)
            for start in starts:
                if (
                    start < EDGE_GUARD_SEC
                    or start + horizon > duration - EDGE_GUARD_SEC
                ):
                    continue
                index.append(
                    {
                        "dir": folder,
                        "segment_id": seg["segment_id"],
                        "subject_id": manifest["subject_id"],
                        "start": float(start),
                        "label": int(seg["action_class"]),
                    }
                )

    if not index:
        raise ValueError(f"no usable windows found under {root}")
    return index


def get_window(eeg, imu, start, n):
    """(x, y) for one window, before any scaling, or None if a side runs short."""
    c = int(round(start * EEG_HZ))  # same index for the EEG and the 200 Hz target
    if c < 1 or c + n > eeg.shape[1]:
        return None

    blocks = []
    for dev in DEVICES:
        if dev not in imu:
            return None
        _, delta = imu[dev]
        if c + n > len(delta):
            return None
        blocks.append(delta[c : c + n])

    return eeg[:, c : c + n], np.concatenate(blocks, axis=1)


def all_segment_ids(root, subjects=None):
    """Every task segment id under root, sorted."""
    keep = set(subjects) if subjects else None
    ids = []
    for subject_dir in find_subjects(root):
        manifest = json.loads((subject_dir / "manifest.json").read_text())
        if keep and manifest["subject_id"] not in keep:
            continue
        ids += [
            s["segment_id"]
            for s in manifest["segments"]
            if s.get("category") == CATEGORY
        ]
    return sorted(ids)


def split_ids(ids, fractions, seed=0):
    """Split ids into parts, one list per fraction.

    Rounding is corrected so the parts always add up to the number of ids, and
    every part is checked to be non-empty. No id can land in two parts.
    """
    fractions = tuple(float(f) for f in fractions)
    if any(f < 0 for f in fractions):
        raise ValueError(f"fractions must be non-negative, got {fractions}")
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(f"fractions must add up to 1.0, got {sum(fractions):.6f}")

    n = len(ids)
    counts = [int(round(n * f)) for f in fractions]
    while sum(counts) > n:
        counts[counts.index(max(counts))] -= 1
    while sum(counts) < n:
        counts[counts.index(max(counts))] += 1
    for count, fraction in zip(counts, fractions):
        if fraction > 0 and count < 1:
            raise ValueError(
                f"{n} segments cannot fill the part with fraction {fraction} "
                f"with fractions {fractions} (that gives {counts})"
            )

    rng = np.random.default_rng(seed)
    shuffled = [ids[i] for i in rng.permutation(n)]
    parts, start = [], 0
    for count in counts:
        parts.append(sorted(shuffled[start : start + count]))
        start += count
    return tuple(parts)


def split_segments(root, val_fraction=0.1, seed=0):
    ids = all_segment_ids(root)
    return split_ids(ids, (1.0 - val_fraction, val_fraction), seed)


def normalise(y, mean, std, clip: float | None = CLIP):
    y = (y - mean) / std
    if clip is not None:
        np.clip(y, -clip, clip, out=y)
    return y.astype(np.float32, copy=False)


def compute_stats(root, segments=None, horizon=1.0, stride=1.0, subjects=None):
    index = build_index(root, subjects, segments, horizon, stride)
    n = int(round(float(horizon) * EEG_HZ))

    total = np.zeros(len(Y_COLS))
    total_sq = np.zeros(len(Y_COLS))
    count = 0

    by_dir = OrderedDict()
    for r in index:
        by_dir.setdefault(r["dir"], []).append(r["start"])

    for seg_dir, starts in by_dir.items():
        _, eeg, imu = load_segment(seg_dir)
        for start in starts:
            out = get_window(eeg, imu, start, n)
            if out is None:
                continue
            _, y = out
            total += y.sum(axis=0, dtype=np.float64)
            total_sq += (y.astype(np.float64) ** 2).sum(axis=0)
            count += y.shape[0]

    mean = total / count
    var = np.maximum(total_sq / count - mean**2, 1e-12)

    return {
        "columns": Y_COLS,
        "mean": mean.tolist(),
        "std": np.sqrt(var).tolist(),
        "rows": int(count),
        "horizon": float(horizon),
        "stride": float(stride),
        "segments": sorted({r["segment_id"] for r in index}),
    }


def save_stats(path, stats):
    Path(path).write_text(json.dumps(stats, indent=2))


def load_stats(path):
    return json.loads(Path(path).read_text())


class EEGDataset(Dataset):
    """EEG windows paired with the IMU change over the same window.

    root        folder holding P0001, P0002, ...
    subjects    optional list of subject ids to keep, e.g. ["P0001"]
    segments    optional list of segment ids to keep (use for a train/val split)
    horizon     window length in seconds
    stride      step between window starts
    preload     True : cut every sample once in __init__, __getitem__ is an index.
                False: keep a few segments in a cache and cut on demand.
    stats       target statistics from compute_stats: a dict, a JSON path, or
                None to return the raw delta unscaled.
    clip        clip value applied after scaling, or None to skip clipping.
    """

    def __init__(
        self,
        root,
        subjects=None,
        segments=None,
        horizon=1.0,
        stride=1.0,
        preload=True,
        cache_segments=8,
        stats=None,
        clip: float | None = CLIP,
    ):
        self.horizon = float(horizon)
        self.stride = float(stride)
        self.n = int(round(self.horizon * EEG_HZ))  # EEG columns = target steps
        self.index = build_index(root, subjects, segments, self.horizon, self.stride)

        if stats is None:
            self.mean = self.std = None
        else:
            if isinstance(stats, (str, Path)):
                stats = load_stats(stats)
            if stats["columns"] != Y_COLS:
                raise ValueError("statistics are for a different column order")
            self.mean = np.asarray(stats["mean"], dtype=np.float32)
            self.std = np.asarray(stats["std"], dtype=np.float32)
        self.clip = clip
        self.stats = stats

        self.preload = bool(preload)
        self.cache_segments = int(cache_segments)
        self._cache = OrderedDict()
        self.samples = self._preload() if self.preload else None

    def nbytes(self):
        """Size of the preloaded arrays."""
        return len(self.index) * (self.n * 32 + self.n * len(Y_COLS)) * 4

    def _prepare(self, y):
        """Raw delta to model input: per-column scaling, then clipping."""
        if self.mean is None:
            return y
        return normalise(y, self.mean, self.std, self.clip)

    def _preload(self):
        """Every window, in index order, as its own arrays."""
        by_dir = OrderedDict()
        for i, r in enumerate(self.index):
            by_dir.setdefault(r["dir"], []).append(i)

        samples = [None] * len(self.index)
        for seg_dir, idxs in by_dir.items():
            _, eeg, imu = load_segment(seg_dir)
            for i in idxs:
                r = self.index[i]
                out = get_window(eeg, imu, r["start"], self.n)
                if out is None:
                    raise RuntimeError(
                        f"window vanished: {r['segment_id']} at {r['start']}"
                    )
                x, y = out
                samples[i] = (
                    np.array(x, copy=True),
                    self._prepare(y),
                    r["label"],
                )
        return samples

    def _segment(self, seg_dir):
        """Segment arrays, from the cache when possible."""
        if seg_dir in self._cache:
            self._cache.move_to_end(seg_dir)
            return self._cache[seg_dir]
        seg = load_segment(seg_dir)
        self._cache[seg_dir] = seg
        if len(self._cache) > self.cache_segments:
            self._cache.popitem(last=False)
        return seg

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        if self.preload:
            assert self.samples is not None
            x, y, label = self.samples[i]
        else:
            r = self.index[i]
            _, eeg, imu = self._segment(r["dir"])
            out = get_window(eeg, imu, r["start"], self.n)
            if out is None:
                raise RuntimeError(
                    f"window vanished: {r['segment_id']} at {r['start']}"
                )
            x, raw = out
            y, label = self._prepare(raw), r["label"]
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.tensor(label, dtype=torch.long),
        )

    def record(self, i):
        """Where item i came from, for debugging and plots."""
        return dict(self.index[i])

    def segment_ids(self):
        """Segment id of every item, for a grouped train/val split."""
        return [r["segment_id"] for r in self.index]


def load_dataset(
    root: str | Path,
    train_split: float = 0.95,
    test_split: float | None = 0.05,
    val_split: float | None = None,
    subjects=None,
    segments=None,
    horizon: float = 1.0,
    stride: float = 1.0,
    seed: int = 0,
    stats_path: str | Path | None = "target_stats.json",
    preload: bool = True,
    clip: float | None = CLIP,
):
    """Train/validation/test datasets from one root.

    Splits are applied to segments, never to windows, so one recording cannot
    appear in two splits. subjects and segments only narrow the pool the splits
    are drawn from. The target scale is fitted on the training segments and is
    reused from stats_path when that file was made from the same segments.

    Returns (train, val, test). A split whose fraction is None is returned as
    None and is not built.
    """
    if not 0.0 < float(train_split) <= 1.0:
        raise ValueError(f"train_split must be in (0, 1], got {train_split}")

    val_fraction = 0.0 if val_split is None else float(val_split)
    test_fraction = 0.0 if test_split is None else float(test_split)
    fractions = (float(train_split), val_fraction, test_fraction)

    if any(f < 0 for f in fractions):
        raise ValueError(f"split fractions must be non-negative, got {fractions}")
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(
            "train_split + val_split + test_split must add up to 1.0, "
            f"got {sum(fractions):.6f}"
        )
    if float(horizon) <= 0 or float(stride) <= 0:
        raise ValueError(f"horizon and stride must be positive, got {horizon}, {stride}")

    pool = all_segment_ids(root, subjects)
    if not pool:
        raise ValueError(f"no task segments found under {root} for subjects={subjects}")
    if segments:
        wanted = set(segments)
        pool = [s for s in pool if s in wanted]
        if not pool:
            raise ValueError("none of the requested segments exist under this root")

    train_ids, val_ids, test_ids = split_ids(pool, fractions, seed)

    stats = None
    if stats_path is not None and Path(stats_path).exists():
        cached = load_stats(stats_path)
        if (
            cached.get("segments") == train_ids
            and cached.get("horizon") == float(horizon)
            and cached.get("stride") == float(stride)
            and cached.get("columns") == Y_COLS
        ):
            stats = cached
    if stats is None:
        stats = compute_stats(root, segments=train_ids, horizon=horizon, stride=stride)
        if stats_path is not None:
            save_stats(stats_path, stats)

    def build(ids):
        if not ids:
            return None
        return EEGDataset(
            root=root,
            subjects=subjects,
            segments=ids,
            horizon=horizon,
            stride=stride,
            preload=preload,
            stats=stats,
            clip=clip,
        )

    return build(train_ids), build(val_ids), build(test_ids)