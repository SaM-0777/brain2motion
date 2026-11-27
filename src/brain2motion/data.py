from pathlib import Path
from collections import OrderedDict
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMU_FILE = "imu_respaced.parquet"

EEG_HZ = 200  # eeg/clean.npy
IMU_ROWS_PER_SEC = 200  # rows taken per second of window
EDGE_GUARD_SEC = 0.15  # skip windows this close to a segment edge
CATEGORY = "task"

FEATURES = [
    "AccX_g",
    "AccY_g",
    "AccZ_g",
    "GyroX_dps",
    "GyroY_dps",
    "GyroZ_dps",
    "AngleX_deg",
    "AngleY_deg",
    "AngleZ_deg",
    "QuatW",
    "QuatX",
    "QuatY",
    "QuatZ",
]
DEVICES = ["imu_1", "imu_2", "imu_3", "imu_4"]
ANGLE_SLICE = slice(FEATURES.index("AngleX_deg"), FEATURES.index("AngleZ_deg") + 1)
Y_COLS = [f"{dev}_{f}" for dev in DEVICES for f in FEATURES]  # 52 column names of y


def find_subjects(root):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    return sorted(p.parent for p in root.glob("*/manifest.json"))


def load_segment(seg_dir):
    meta = json.loads((seg_dir / "meta.json").read_text())
    eeg = np.load(seg_dir / "eeg" / "clean.npy")
    table = pd.read_parquet(
        seg_dir / "imu" / IMU_FILE, columns=["device", "ts"] + FEATURES
    )
    t0 = meta["start_ts"]
    imu = {}
    for dev, g in table.groupby("device"):
        if dev not in DEVICES:
            continue
        values = np.array(g[FEATURES].to_numpy(), dtype=np.float32)
        values[:, ANGLE_SLICE] = np.unwrap(values[:, ANGLE_SLICE], period=360, axis=0)
        imu[dev] = (g["ts"].to_numpy(np.float64) - t0, values)
    return meta, eeg, imu


def get_window(eeg, imu, start, n_eeg, n_imu):
    c = int(round(start * EEG_HZ))
    if c + n_eeg > eeg.shape[1]:
        return None

    blocks = []
    for dev in DEVICES:
        if dev not in imu:
            return None
        times, values = imu[dev]
        j = int(np.searchsorted(times, start))
        if j + n_imu > len(times):
            return None
        blocks.append(values[j : j + n_imu])

    return eeg[:, c : c + n_eeg], np.concatenate(blocks, axis=1)


def split_segments(root, val_fraction=0.2, seed=0):
    ids = []
    for subject_dir in find_subjects(root):
        manifest = json.loads((subject_dir / "manifest.json").read_text())
        ids += [
            s["segment_id"]
            for s in manifest["segments"]
            if s.get("category") == CATEGORY
        ]

    rng = np.random.default_rng(seed)
    ids = [ids[i] for i in rng.permutation(len(ids))]
    n_val = max(1, int(round(len(ids) * val_fraction)))
    return sorted(ids[n_val:]), sorted(ids[:n_val])


class EEGDataset(Dataset):
    """Time windows of EEG paired with the four IMU sensors.

    root        folder holding P0001, P0002, ...
    subjects    optional list of subject ids to keep, e.g. ["P0001"]
    segments    optional list of segment ids to keep (use for a train/val split)
    horizon     window length in seconds
    stride      step between window starts
    preload     True : cut every sample once in __init__, __getitem__ is an index.
                False: keep a few segments in a cache and cut on demand.
    """

    def __init__(
        self,
        root,
        subjects=None,
        segments=None,
        horizon=1.0,
        stride=1.0,
        preload=False,
        cache_segments=8,
    ):
        self.horizon = float(horizon)
        self.stride = float(stride)
        self.n_eeg = int(round(self.horizon * EEG_HZ))
        self.n_imu = int(round(self.horizon * IMU_ROWS_PER_SEC))

        keep_subjects = set(subjects) if subjects else None
        keep_segments = set(segments) if segments else None

        self.index = []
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
                starts = np.arange(0.0, duration - self.horizon + 1e-9, self.stride)
                for start in starts:
                    if (
                        start < EDGE_GUARD_SEC
                        or start + self.horizon > duration - EDGE_GUARD_SEC
                    ):
                        continue
                    self.index.append(
                        {
                            "dir": folder,
                            "segment_id": seg["segment_id"],
                            "subject_id": manifest["subject_id"],
                            "start": float(start),
                            "label": int(seg["action_class"]),
                        }
                    )

        if not self.index:
            raise ValueError(f"no usable windows found under {root}")

        self.preload = bool(preload)
        self.cache_segments = int(cache_segments)
        self._cache = OrderedDict()
        self.samples = self._get_sample() if self.preload else None

    def _get_sample(self):
        by_dir = OrderedDict()
        for i, r in enumerate(self.index):
            by_dir.setdefault(r["dir"], []).append(i)

        samples = [None] * len(self.index)
        for seg_dir, idxs in by_dir.items():
            _, eeg, imu = load_segment(seg_dir)
            for i in idxs:
                r = self.index[i]
                out = get_window(eeg, imu, r["start"], self.n_eeg, self.n_imu)
                if out is None:
                    raise RuntimeError(
                        f"window vanished: {r['segment_id']} at {r['start']}"
                    )
                x, y = out
                samples[i] = (
                    np.array(x, copy=True),
                    np.array(y, copy=True),
                    r["label"],
                )
        return samples

    def _segment(self, seg_dir):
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
            x, y, label = self.samples[i]
        else:
            r = self.index[i]
            _, eeg, imu = self._segment(r["dir"])
            x, y = get_window(eeg, imu, r["start"], self.n_eeg, self.n_imu)
            label = r["label"]
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.tensor(label, dtype=torch.long),
        )

    def record(self, i):
        return dict(self.index[i])

    def segment_ids(self):
        return [r["segment_id"] for r in self.index]


def load_dataset(data_root: Path):
    pass
