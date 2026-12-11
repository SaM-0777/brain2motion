import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
import tyro
from safetensors.torch import load_file
from tqdm import tqdm

from brain2motion.egobrain_mini.config import Args
from brain2motion.egobrain_mini.data import EEG_HZ, Y_COLS
from brain2motion.egobrain_mini.model import Model

DEFAULT_STATS = Path("target_stats.json")


@dataclass
class Options:
    model: Path
    eeg: Path
    output: Path = Path("motion_delta.npy")
    stats: Path = DEFAULT_STATS
    steps: int | None = None
    hop: float = 1.0
    batch_size: int = 8
    seed: int = 0
    device: str = ""
    format: Literal["npy", "parquet"] = "npy"


def read_args(model_path: Path) -> Args:
    model_path = Path(model_path)
    sidecar = model_path.with_name(f"{model_path.stem}.json")
    if not sidecar.exists():
        raise FileNotFoundError(
            f"no argument sidecar beside {model_path.name}; expected {sidecar.name} in "
            f"{model_path.parent}. The architecture is rebuilt from the checkpoint, so the "
            f"json has to travel with the safetensors file."
        )
    saved = json.loads(sidecar.read_text()).get("args", {})
    return Args(**{key: value for key, value in saved.items() if key in Args.__dataclass_fields__})


def read_eeg(path: Path) -> np.ndarray:
    path = Path(path)
    source = path / "eeg" / "clean.npy" if path.is_dir() else path
    if not source.exists():
        raise FileNotFoundError(f"no EEG signal at {source}")
    signal = np.load(source)
    if signal.ndim != 2:
        raise ValueError(f"EEG must be [channels, samples], got {signal.shape}")
    return np.ascontiguousarray(signal, dtype=np.float32)


def read_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"no target statistics at {path}. Without them the deltas stay in the "
            f"standardised space the model was trained in."
        )
    stats = json.loads(path.read_text())
    return (
        np.asarray(stats["mean"], dtype=np.float32),
        np.asarray(stats["std"], dtype=np.float32),
    )


def cut(signal: np.ndarray, width: int, hop: int) -> np.ndarray:
    if signal.shape[1] < width:
        raise ValueError(
            f"EEG has {signal.shape[1]} samples, a window needs {width}"
        )
    return np.stack(
        [signal[:, start : start + width] for start in range(0, signal.shape[1] - width + 1, hop)]
    )


def resolve_device(requested: str) -> torch.device:
    chosen = requested
    if chosen == "cuda" and not torch.cuda.is_available():
        chosen = "mps" if torch.backends.mps.is_available() else "cpu"
    if chosen == "mps" and not torch.backends.mps.is_available():
        chosen = "cpu"
    return torch.device(chosen)


def write(path: Path, delta: np.ndarray, kind: str, starts: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "npy":
        np.save(path, delta)
        return

    windows, steps, channels = delta.shape
    frame = pd.DataFrame(delta.reshape(-1, channels), columns=Y_COLS)
    frame.insert(0, "step", np.tile(np.arange(steps), windows))
    frame.insert(0, "start_sec", np.repeat(starts, steps))
    frame.to_parquet(path, index=False)


def main(options: Options) -> None:
    args = read_args(options.model)

    device = resolve_device(options.device or args.device)
    model = Model(args).to(device)
    model.load_state_dict(load_file(str(options.model)))
    model.eval()

    width = args.stride * int(round(args.temporal_horizon * args.rate))
    expected = int(round(args.temporal_horizon * EEG_HZ))
    if width != expected:
        raise ValueError(
            f"the encoder covers {width} samples per window but the data is cut at "
            f"{expected}; stride {args.stride} and rate {args.rate} no longer describe "
            f"a {args.temporal_horizon}s window at {EEG_HZ} Hz"
        )

    hop = max(1, int(round(options.hop * EEG_HZ)))
    signal = read_eeg(options.eeg)
    if signal.shape[0] != args.channels:
        raise ValueError(
            f"EEG has {signal.shape[0]} channels, the model expects {args.channels}"
        )

    batches = cut(signal, width, hop)
    starts = np.arange(len(batches)) * hop / EEG_HZ
    mean, std = read_stats(options.stats)

    torch.manual_seed(options.seed)
    generated = []
    progress = tqdm(total=len(batches), unit="window", desc="sampling", leave=False)
    for start in range(0, len(batches), options.batch_size):
        window = torch.from_numpy(batches[start : start + options.batch_size]).to(device)
        generated.append(model.sample(window, steps=options.steps).float().cpu())
        progress.update(window.shape[0])
    progress.close()

    delta = torch.cat(generated).numpy() * std + mean
    write(options.output, delta, options.format, starts)

    device_energy = np.sqrt((delta**2).mean(axis=(0, 1))).reshape(4, 6).mean(axis=1)
    print(f"\n{len(batches)} windows x {delta.shape[1]} steps x {delta.shape[2]} channels")
    print(
        f"device {device}  sampling steps {options.steps or args.sampling_steps}  "
        f"hop {options.hop}s  seed {options.seed}"
    )
    print(
        f"delta range {delta.min():.4f} .. {delta.max():.4f}  mean {delta.mean():.5f}  "
        f"rms per device {np.round(device_energy, 4).tolist()}"
    )
    print(f"wrote {options.output.resolve()}")


if __name__ == "__main__":
    main(tyro.cli(Options))
