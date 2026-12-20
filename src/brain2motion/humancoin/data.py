import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import signal
from torch.utils.data import Dataset

EEG_HZ = 250
MOTION_HZ = 30.0
WINDOW_SEC = 8.0
STRIDE_SEC = 1.0

N_EEG = int(round(WINDOW_SEC * EEG_HZ))
N_MOTION = int(round(WINDOW_SEC * MOTION_HZ))
STRIDE = int(round(STRIDE_SEC * MOTION_HZ))
EDGE_GUARD = STRIDE

CONTEXT_SEC = 2.0
N_CONTEXT = int(round(CONTEXT_SEC * MOTION_HZ))
N_EEG_CONTEXT = int(round(CONTEXT_SEC * EEG_HZ))

EEG_CHANNELS = 128
AUX_CHANNELS = ("VEOG", "HEOG", "EKG", "EMG")
BAND = (0.5, 45.0)
NOTCH_HZ = 50.0
NOTCH_Q = 30.0
CLIP = 6.0
STD_FLOOR = 0.02

POSE = ("x", "y", "z", "roll", "pitch", "yaw")

Y_COLS = (
    [f"chest_{i}" for i in range(6)]
    + ["left_x", "left_y", "left_z"]
    + [f"left_rot_{i}" for i in range(6)]
    + ["right_x", "right_y", "right_z"]
    + [f"right_rot_{i}" for i in range(6)]
)

REQUIRED = (
    "master_index.parquet",
    "observation.eeg_raw.parquet",
    "observation.chest_pose.parquet",
    "observation.left_wrist_pose.parquet",
    "observation.right_wrist_pose.parquet",
)


def find_tasks(root):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    tasks = sorted(path.parent.parent for path in root.glob("*/meta/info.json"))
    if not tasks:
        raise FileNotFoundError(f"no */meta/info.json under {root}")
    return tasks


def read_info(task_dir):
    return json.loads((Path(task_dir) / "meta" / "info.json").read_text())


def task_episodes(task_dir):
    return sorted(
        path
        for path in Path(task_dir).glob("data/chunk-*/*")
        if all((path / name).is_file() for name in REQUIRED)
    )


def episode_id(ep_dir):
    ep_dir = Path(ep_dir)
    return f"{ep_dir.parents[2].name}:{ep_dir.name}"


def all_episode_ids(root):
    return sorted(
        episode_id(ep_dir)
        for task in find_tasks(root)
        for ep_dir in task_episodes(task)
    )


def split_ids(ids, fractions, seed=0):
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
        counts[counts.index(min(counts))] += 1
    for count, fraction in zip(counts, fractions):
        if fraction > 0 and count < 1:
            raise ValueError(
                f"{n} episodes cannot fill the part with fraction {fraction} "
                f"with fractions {fractions} (that gives {counts})"
            )

    rng = np.random.default_rng(seed)
    shuffled = [ids[i] for i in rng.permutation(n)]
    parts, start = [], 0
    for count in counts:
        parts.append(sorted(shuffled[start : start + count]))
        start += count
    return tuple(parts)


def euler_to_matrix(rpy):
    r, p, y = np.radians(rpy).T
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    zero, one = np.zeros_like(r), np.ones_like(r)
    rx = np.stack([one, zero, zero, zero, cr, -sr, zero, sr, cr], -1).reshape(-1, 3, 3)
    ry = np.stack([cp, zero, sp, zero, one, zero, -sp, zero, cp], -1).reshape(-1, 3, 3)
    rz = np.stack([cy, -sy, zero, sy, cy, zero, zero, zero, one], -1).reshape(-1, 3, 3)
    return rz @ ry @ rx


def sixd(mat):
    return np.concatenate([mat[:, :, 0], mat[:, :, 1]], axis=1)


def read_pose(ep_dir, name, times):
    table = pd.read_parquet(Path(ep_dir) / f"observation.{name}.parquet")
    stamp = table["timestamp"].to_numpy(np.float64)
    return np.stack(
        [np.interp(times, stamp, table[col].to_numpy(np.float64)) for col in POSE],
        axis=1,
    )


def read_motion(ep_dir, times):
    chest = read_pose(ep_dir, "chest_pose", times)
    left = read_pose(ep_dir, "left_wrist_pose", times)
    right = read_pose(ep_dir, "right_wrist_pose", times)

    frame = euler_to_matrix(chest[:, 3:6])
    mount = frame[0]
    chest_rel = frame[0].T @ frame

    pos_left = np.einsum("nji,nj->ni", frame, left[:, :3] - chest[:, :3]) @ mount.T
    pos_right = np.einsum("nji,nj->ni", frame, right[:, :3] - chest[:, :3]) @ mount.T

    wrist_left = euler_to_matrix(left[:, 3:6])
    wrist_right = euler_to_matrix(right[:, 3:6])
    hand_left = wrist_left @ wrist_left[0].T
    hand_right = wrist_right @ wrist_right[0].T

    return np.concatenate(
        [sixd(chest_rel), pos_left, sixd(hand_left), pos_right, sixd(hand_right)],
        axis=1,
    ).astype(np.float32)


def read_eeg(ep_dir, times):
    info = read_info(Path(ep_dir).parents[2])
    names = info["features"]["observation.eeg_raw"]["names"]
    keep = [name for name in names if name not in AUX_CHANNELS][:EEG_CHANNELS]

    table = pd.read_parquet(
        Path(ep_dir) / "observation.eeg_raw.parquet", columns=["timestamp"] + keep
    )
    stamp = table["timestamp"].to_numpy(np.float64)
    raw = table[keep].to_numpy(np.float64)

    span = float(times[-1] - times[0])
    grid = np.arange(0.0, span + 1e-9, 1.0 / EEG_HZ)
    eeg = np.stack(
        [np.interp(grid, stamp - stamp[0], raw[:, j]) for j in range(raw.shape[1])]
    )

    band = signal.butter(4, BAND, btype="bandpass", fs=EEG_HZ, output="sos")
    eeg = signal.sosfiltfilt(band, eeg, axis=1)
    b, a = signal.iirnotch(NOTCH_HZ, NOTCH_Q, fs=EEG_HZ)
    eeg = signal.sosfiltfilt(signal.tf2sos(b, a), eeg, axis=1)

    centre = eeg.mean(axis=1, keepdims=True)
    scale = eeg.std(axis=1, keepdims=True) + 1e-6
    return ((eeg - centre) / scale).astype(np.float32)


def load_episode(ep_dir):
    master = pd.read_parquet(Path(ep_dir) / "master_index.parquet")
    times = master["timestamp"].to_numpy(np.float64)
    return {
        "eeg": read_eeg(ep_dir, times),
        "motion": read_motion(ep_dir, times),
        "task": master["task_index"].to_numpy(np.int64),
    }


def build_index(root, episodes=None, window=N_MOTION, stride=STRIDE):
    keep = set(episodes) if episodes else None
    index = []
    for task in find_tasks(root):
        for ep_dir in task_episodes(task):
            name = episode_id(ep_dir)
            if keep and name not in keep:
                continue
            frames = len(
                pd.read_parquet(ep_dir / "master_index.parquet", columns=["timestamp"])
            )
            for start in range(0, frames - window - EDGE_GUARD + 1, stride):
                index.append({"dir": ep_dir, "episode": name, "start": int(start)})
    if not index:
        raise ValueError(f"no usable windows under {root}")
    return index


def compute_stats(root, episodes=None, window=N_MOTION, stride=STRIDE):
    index = build_index(root, episodes, window, stride)
    total = np.zeros(len(Y_COLS))
    total_sq = np.zeros(len(Y_COLS))
    count = 0
    cache = {}
    for record in index:
        key = record["episode"]
        if key not in cache:
            cache[key] = load_episode(record["dir"])["motion"]
        start = record["start"]
        block = cache[key][start : start + window].astype(np.float64)
        total += block.sum(axis=0)
        total_sq += (block**2).sum(axis=0)
        count += block.shape[0]

    mean = total / count
    var = np.maximum(total_sq / count - mean**2, 1e-12)
    std = np.maximum(np.sqrt(var), STD_FLOOR)
    return {
        "columns": Y_COLS,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "rows": int(count),
        "window": int(window),
        "stride": int(stride),
        "episodes": sorted({r["episode"] for r in index}),
    }


def save_stats(path, stats):
    Path(path).write_text(json.dumps(stats, indent=2))


def load_stats(path):
    return json.loads(Path(path).read_text())


def normalise(y, mean, std, clip=CLIP):
    out = (y - mean) / std
    if clip is not None:
        np.clip(out, -clip, clip, out=out)
    return out.astype(np.float32, copy=False)


class HumanCOINDataset(Dataset):
    def __init__(
        self,
        root,
        episodes=None,
        window=N_MOTION,
        stride=STRIDE,
        cache_size=4,
        stats=None,
        clip=CLIP,
        cache_dir=None,
    ):
        self.window = int(window)
        self.stride = int(stride)
        self.index = build_index(root, episodes, self.window, self.stride)
        self.cache_size = int(cache_size)
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else None
        self._cache = OrderedDict()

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

    def __len__(self):
        return len(self.index)

    def _episode(self, ep_dir):
        key = episode_id(ep_dir)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        path = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self.cache_dir / f"{key.replace(':', '_')}.npz"
            if path.is_file():
                with np.load(path) as handle:
                    data = {name: np.asarray(handle[name]) for name in handle.files}
                self._remember(key, data)
                return data

        data = load_episode(ep_dir)
        if path is not None:
            np.savez(path, **data)
        self._remember(key, data)
        return data

    def _remember(self, key, data):
        self._cache[key] = data
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def __getitem__(self, index):
        record = self.index[index]
        data = self._episode(record["dir"])
        start = record["start"]

        offset = int(round(start * EEG_HZ / MOTION_HZ))
        signals = np.zeros(
            (data["eeg"].shape[0], N_EEG_CONTEXT + N_EEG), dtype=np.float32
        )
        begin = offset - N_EEG_CONTEXT
        if begin < 0:
            signals[:, N_EEG_CONTEXT - offset :] = data["eeg"][:, : offset + N_EEG]
        else:
            signals[:, :] = data["eeg"][:, begin : offset + N_EEG]

        motion = data["motion"][start : start + self.window]
        history = min(start, N_CONTEXT)
        context = np.zeros((N_CONTEXT, motion.shape[1]), dtype=np.float32)
        if history:
            context[N_CONTEXT - history :] = data["motion"][
                start - history : start
            ]
            if self.mean is not None:
                context[N_CONTEXT - history :] = normalise(
                    context[N_CONTEXT - history :], self.mean, self.std, self.clip
                )

        if self.mean is not None:
            motion = normalise(motion, self.mean, self.std, self.clip)

        return (
            torch.from_numpy(np.array(signals, copy=True)),
            torch.from_numpy(np.array(motion, copy=True)),
            torch.from_numpy(context),
            torch.tensor(history, dtype=torch.long),
            torch.tensor(int(data["task"][start]), dtype=torch.long),
        )

    def record(self, i):
        return dict(self.index[i])

    def episode_ids(self):
        return [record["episode"] for record in self.index]


def load_dataset(
    root,
    train_split=1.0,
    val_split=0.0,
    test_split=0.0,
    seed=0,
    episodes=None,
    window=N_MOTION,
    stride=STRIDE,
    stats_path="humancoin_target_stats.json",
    clip=CLIP,
    cache_dir=None,
):
    fractions = (
        float(train_split),
        0.0 if val_split is None else float(val_split),
        0.0 if test_split is None else float(test_split),
    )
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError(
            f"split fractions must add up to 1.0, got {sum(fractions):.6f}"
        )

    pool = all_episode_ids(root)
    if episodes:
        wanted = set(episodes)
        pool = [name for name in pool if name in wanted]
        if not pool:
            raise ValueError("none of the requested episodes exist under this root")

    train_ids, val_ids, test_ids = split_ids(pool, fractions, seed)

    stats = None
    if stats_path is not None and Path(stats_path).exists():
        cached = load_stats(stats_path)
        if (
            cached.get("episodes") == train_ids
            and cached.get("window") == int(window)
            and cached.get("stride") == int(stride)
            and cached.get("columns") == Y_COLS
        ):
            stats = cached
    if stats is None:
        stats = compute_stats(root, episodes=train_ids, window=window, stride=stride)
        if stats_path is not None:
            save_stats(stats_path, stats)

    def build(ids):
        if not ids:
            return None
        return HumanCOINDataset(
            root=root,
            episodes=ids,
            window=window,
            stride=stride,
            stats=stats,
            clip=clip,
            cache_dir=cache_dir,
        )

    return build(train_ids), build(val_ids), build(test_ids)
