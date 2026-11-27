from pathlib import Path
from typing import NamedTuple
import json
import numpy as np
import pandas as pd

FILE_NAME = "imu_respaced.parquet"

# ---------------------------------------------------------------- settings
TIME_HORIZON_SEC = 1.0
TIME_STRIDE_SEC = 1.0
EEG_HZ = 200
IMU_ROWS_PER_SEC = 200
EDGE_GUARD_SEC = 0.15
CATEGORY = "task"

FEATS = [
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
DEVS = ["imu_1", "imu_2", "imu_3", "imu_4"]
ANGLE_SLICE = slice(FEATS.index("AngleX_deg"), FEATS.index("AngleZ_deg") + 1)
Y_COLS = [f"{dev}_{f}" for dev in DEVS for f in FEATS]  # 52 names, column order of y


class Sample(NamedTuple):
    x: np.ndarray  # EEG      (32, n_eeg)
    y: np.ndarray  # sensors  (n_imu, 52)  = 4 devices x 13 channels
    label: int  # action_class of the segment
    segment_id: str
    start: float  # window start in seconds from the segment's start_ts


def find_imu_files(root):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    return sorted(root.rglob(FILE_NAME))


def load_segment(seg_dir):
    """meta, eeg (32,N), and {device: (t_seconds, values (rows,13))}."""
    meta = json.loads((seg_dir / "meta.json").read_text())
    eeg = np.load(seg_dir / "eeg" / "clean.npy")
    table = pd.read_parquet(
        seg_dir / "imu" / FILE_NAME, columns=["device", "ts"] + FEATS
    )
    t0 = meta["start_ts"]
    imu = {}
    for dev, g in table.groupby("device"):
        if dev not in DEVS:
            continue
        x = np.array(g[FEATS].to_numpy(), dtype=np.float32)
        x[:, ANGLE_SLICE] = np.unwrap(x[:, ANGLE_SLICE], period=360, axis=0)
        imu[dev] = (g["ts"].to_numpy(np.float64) - t0, x)
    return meta, eeg, imu


def window_starts(duration, horizon, stride):
    return np.arange(0.0, duration - horizon + 1e-9, stride)


def sample_shapes(horizon):
    return int(round(horizon * EEG_HZ)), int(round(horizon * IMU_ROWS_PER_SEC))


def make_sample(seg, start, horizon):
    """(x, y) for one window, or None if either side is too short."""
    meta, eeg, imu = seg
    n_eeg, n_imu = sample_shapes(horizon)

    c = int(round(start * EEG_HZ))
    if c + n_eeg > eeg.shape[1]:
        return None

    blocks = []
    for dev in DEVS:
        if dev not in imu:
            return None
        t, values = imu[dev]
        j = int(np.searchsorted(t, start))
        if j + n_imu > len(t):
            return None
        blocks.append(values[j : j + n_imu])

    return eeg[:, c : c + n_eeg], np.concatenate(blocks, axis=1)


def build_index(root, horizon, stride):
    """Cheap plan: every usable window as a record. Loads no signal data."""
    records = []
    for path in find_imu_files(root):
        seg_dir = path.parent.parent
        meta = json.loads((seg_dir / "meta.json").read_text())
        if meta.get("category") != CATEGORY:
            continue
        duration = meta["duration_sec"]
        for start in window_starts(duration, horizon, stride):
            if start < EDGE_GUARD_SEC or start + horizon > duration - EDGE_GUARD_SEC:
                continue
            records.append(
                {
                    "segment_id": meta["segment_id"],
                    "dir": seg_dir,
                    "start": float(start),
                    "label": meta.get("action_class"),
                }
            )
    return records


def iter_samples(root, horizon, stride):
    """Yield Sample objects. One segment is in memory at a time."""
    records = build_index(root, horizon, stride)
    by_dir = {}
    for r in records:
        by_dir.setdefault(r["dir"], []).append(r)

    for seg_dir in sorted(by_dir):
        seg = load_segment(seg_dir)
        for r in by_dir[seg_dir]:
            out = make_sample(seg, r["start"], horizon)
            if out is None:
                continue
            x, y = out
            yield Sample(
                np.array(x, copy=True),
                np.array(y, copy=True),
                r["label"],
                r["segment_id"],
                r["start"],
            )


def build_samples(root, horizon, stride):
    return list(iter_samples(root, horizon, stride))


def stack(samples):
    X = np.stack([s.x for s in samples])
    Y = np.stack([s.y for s in samples])
    labels = np.array([s.label for s in samples], dtype=np.int64)
    return X, Y, labels


def main(root: Path):
    horizon, stride = TIME_HORIZON_SEC, TIME_STRIDE_SEC
    samples = build_samples(root, horizon, stride)
    print(f"horizon {horizon}s  stride {stride}s   samples: {len(samples)}\n")

    s = samples[0]
    print("one sample:")
    print(
        f"  x (EEG)     {s.x.shape} {s.x.dtype}  mean {s.x.mean():+.3f}  std {s.x.std():.3f}"
    )
    print(
        f"  y (sensors) {s.y.shape} {s.y.dtype}  mean {s.y.mean():+.3f}  std {s.y.std():.3f}"
    )
    print(f"  label {s.label}   segment {s.segment_id}   start {s.start}s")
    print(
        f"  y first row: acc {np.round(s.y[0, 0:3], 3)}  gyro {np.round(s.y[0, 3:6], 2)}  "
        f"quat {np.round(s.y[0, 9:13], 3)}\n"
    )

    n_bytes = sum(v.x.nbytes + v.y.nbytes for v in samples)
    print(f"memory as a list of samples: {n_bytes / 1e9:.2f} GB")
    print(f"Y column names ({len(Y_COLS)}): {Y_COLS[:3]} ... {Y_COLS[-3:]}")

    X, Y, labels = stack(samples)
    print(
        f"stacked: X {X.shape} {X.dtype} {X.nbytes/1e9:.2f} GB | "
        f"Y {Y.shape} {Y.dtype} {Y.nbytes/1e9:.2f} GB | labels {labels.shape}"
    )
    print(f"labels present: {sorted(set(labels.tolist()))}")


if __name__ == "__main__":
    main(Path("data"))
