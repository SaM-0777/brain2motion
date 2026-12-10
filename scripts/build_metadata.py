"""Per-session ECoG normalisation statistics.

Always recomputes from scratch and overwrites the output, so the numbers are
never stale after the data changes.

Stored per session, under ``ecog``, three parallel arrays indexed by the same
channel order:

    channel_indices  recording columns used by the model
    channel_mean     mean of that column over the whole recording
    channel_std      standard deviation of that column over the whole recording
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tyro
from pynwb import NWBHDF5IO
from pynwb.ecephys import ElectricalSeries

from brain2motion.egobrain_mini.data import POSITION_COLUMNS

SCHEMA_VERSION = 2
OUTPUT_NAME = "metadata.json"


@dataclass(frozen=True)
class Args:
    data_root: Path = Path("data")
    output: Path | None = None
    chunk_seconds: float = 600.0
    decimals: int = 4


def find_nwb_files(root: Path) -> list[Path]:
    files = sorted(p for p in root.rglob("*.nwb") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .nwb files under {root.resolve()}")
    return files


def gate_channels(ecog_series: Any, electrodes_df: Any) -> np.ndarray:
    """Channel columns that are marked good and have finite coordinates.

    Coordinates are checked but not stored: a channel without a position cannot
    be fed to the model, so it must not appear in the index list.
    """
    good_rows = np.flatnonzero(electrodes_df["good"].fillna(False).to_numpy(dtype=bool))
    channel_rows = np.asarray(ecog_series.electrodes.data[:], dtype=np.int64)
    channel_indices = np.flatnonzero(np.isin(channel_rows, good_rows))
    if channel_indices.size == 0:
        raise ValueError("no good channels")
    coords = electrodes_df.iloc[channel_rows[channel_indices]][
        list(POSITION_COLUMNS)
    ].to_numpy(dtype=np.float64)
    invalid = int((~np.isfinite(coords)).any(axis=1).sum())
    if invalid:
        raise ValueError(f"{invalid} selected channels have non-finite coordinates")
    return channel_indices


def channel_stats(
    series: Any,
    channel_indices: np.ndarray,
    chunk_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and standard deviation over the whole recording."""
    total = np.zeros(channel_indices.size, dtype=np.float64)
    total_sq = np.zeros(channel_indices.size, dtype=np.float64)
    count = 0
    for start in range(0, int(series.data.shape[0]), chunk_samples):
        block = np.asarray(
            series.data[start : start + chunk_samples], dtype=np.float64
        )[:, channel_indices]
        total += block.sum(axis=0)
        total_sq += np.square(block).sum(axis=0)
        count += block.shape[0]
    if count == 0:
        raise ValueError("ECoG series contains no samples")
    mean = total / count
    variance = np.maximum(total_sq / count - np.square(mean), 0.0)
    return mean, np.sqrt(variance)


def session_statistics(
    path: Path, chunk_seconds: float, decimals: int
) -> dict[str, Any]:
    io = None
    try:
        io = NWBHDF5IO(str(path), mode="r")
        nwbfile = io.read()
        if nwbfile is None:
            raise ValueError("NWB file is empty")

        series_list = [
            s for s in nwbfile.acquisition.values() if isinstance(s, ElectricalSeries)
        ]
        if not series_list:
            raise ValueError("no ElectricalSeries in acquisition")
        ecog = series_list[0]

        electrodes_df = nwbfile.electrodes.to_dataframe()
        if "good" not in electrodes_df.columns:
            raise ValueError("electrodes table has no 'good' column")

        channel_indices = gate_channels(ecog, electrodes_df)
        chunk_samples = max(1, int(chunk_seconds * float(ecog.rate)))
        mean, std = channel_stats(ecog, channel_indices, chunk_samples)
    finally:
        if io is not None:
            io.close()

    return {
        "ecog": {
            "channel_indices": [int(i) for i in channel_indices],
            "channel_mean": [round(float(v), decimals) for v in mean],
            "channel_std": [round(float(v), decimals) for v in std],
        }
    }


def main(args: Args) -> None:
    root = Path(args.data_root)
    output = Path(args.output) if args.output else root / OUTPUT_NAME
    files = find_nwb_files(root)

    sessions: dict[str, Any] = {}
    failed: dict[str, str] = {}
    started = time.time()

    for index, path in enumerate(files, start=1):
        key = path.relative_to(root).with_suffix("").as_posix()
        t0 = time.time()
        try:
            sessions[key] = session_statistics(path, args.chunk_seconds, args.decimals)
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the scan
            failed[key] = f"{type(exc).__name__}: {exc}"
            print(f"[{index}/{len(files)}] FAILED {key}: {failed[key]}")
            continue
        n_channels = len(sessions[key]["ecog"]["channel_indices"])
        print(
            f"[{index}/{len(files)}] ok     {key}  "
            f"{n_channels} ch  ({time.time() - t0:.1f}s)"
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "sessions": sessions,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=4) + "\n")
    tmp.replace(output)

    print("\nSummary")
    print(f"  files scanned:  {len(files)}")
    print(f"  sessions saved: {len(sessions)}")
    print(f"  failed:         {len(failed)}")
    print(f"  elapsed:        {time.time() - started:.1f}s")
    print(f"  written:        {output.resolve()}")


if __name__ == "__main__":
    main(tyro.cli(Args))
