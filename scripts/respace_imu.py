import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def respace(ts, imu_hz):
    """ts: one device's timestamps, sorted. Spread each batch evenly up to the next batch."""
    ts = np.asarray(ts, float)
    out = ts.copy()
    starts = np.flatnonzero(np.r_[True, np.diff(ts) > 0])
    ends = np.r_[starts[1:], len(ts)]
    for a, b in zip(starts, ends):
        nxt = ts[b] if b < len(ts) else ts[a] + (b - a) / imu_hz
        out[a:b] = ts[a] + (nxt - ts[a]) * np.arange(b - a) / (b - a)
    return out


def process_imu_file(imu_path: Path):
    # Each segment's metadata is in its parent directory.
    segment_dir = imu_path.parent.parent
    meta_path = segment_dir / "meta.json"

    if not meta_path.exists():
        print(f"[SKIP] Missing metadata: {meta_path}")
        return False

    with meta_path.open("r") as f:
        meta = json.load(f)

    if "imu_hz" not in meta:
        print(f"[SKIP] imu_hz missing from: {meta_path}")
        return False

    imu_hz = float(meta["imu_hz"])

    if not np.isfinite(imu_hz) or imu_hz <= 0:
        print(f"[SKIP] Invalid imu_hz={imu_hz}: {meta_path}")
        return False

    imu = pd.read_parquet(imu_path)

    required_columns = {"ts", "device"}
    if not required_columns.issubset(imu.columns):
        print(f"[SKIP] Missing required columns in: {imu_path}")
        return False

    if imu.empty:
        print(f"[SKIP] Empty file: {imu_path}")
        return False

    # Preserve the timestamps supplied by the dataset.
    imu["ts_original"] = imu["ts"].copy()

    # Work with positional indices so the original row order is preserved.
    original_ts = imu["ts"].to_numpy(dtype=np.float64)
    respaced_ts = original_ts.copy()
    devices = imu["device"].to_numpy()

    for device in pd.unique(devices):
        positions = np.flatnonzero(devices == device)

        # Stable sorting is important because respace expects sorted timestamps.
        sorted_positions = positions[np.argsort(original_ts[positions], kind="stable")]

        device_ts = original_ts[sorted_positions]

        if not np.all(np.isfinite(device_ts)):
            raise ValueError(f"Non-finite timestamps for device {device} in {imu_path}")

        # Use the official function exactly as provided.
        new_ts = respace(device_ts, imu_hz)

        # Assign results back to their original row positions.
        respaced_ts[sorted_positions] = new_ts

        # Basic validation.
        if len(new_ts) > 1 and not np.all(np.diff(new_ts) > 0):
            raise ValueError(
                f"Respaced timestamps are not strictly increasing "
                f"for {device} in {imu_path}"
            )

    imu["ts"] = respaced_ts

    # Save beside the original; never overwrite the source file.
    output_path = imu_path.with_name("imu_respaced.parquet")
    imu.to_parquet(output_path, index=False)

    print(
        f"[OK] {imu_path}\n"
        f"     Output: {output_path}\n"
        f"     IMU frequency: {imu_hz} Hz\n"
        f"     Rows: {len(imu)}\n"
        f"     Devices: {', '.join(map(str, pd.unique(devices)))}"
    )

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Respace IMU timestamps across all P00* subject folders."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data"),
        help="Dataset root containing P00* subject folders (default: data)",
    )
    args = parser.parse_args()

    root = args.root.resolve()

    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root does not exist: {root}")

    subject_dirs = sorted(path for path in root.glob("P00*") if path.is_dir())

    if not subject_dirs:
        print(f"No P00* subject folders found in {root}")
        return

    imu_files = []
    for subject_dir in subject_dirs:
        imu_files.extend(subject_dir.rglob("imu.parquet"))

    imu_files = sorted(imu_files)

    print(f"Dataset root: {root}")
    print(f"Subject folders: {len(subject_dirs)}")
    print(f"IMU files found: {len(imu_files)}")
    print("-" * 70)

    successful = 0
    failed = 0

    for imu_path in imu_files:
        try:
            if process_imu_file(imu_path):
                successful += 1
            else:
                failed += 1
        except Exception as exc:
            failed += 1
            print(f"[ERROR] {imu_path}\n        {exc}")

    print("\n" + "=" * 70)
    print("Processing complete")
    print(f"Successfully processed: {successful}")
    print(f"Skipped/failed: {failed}")
    print(f"Total IMU files: {len(imu_files)}")


if __name__ == "__main__":
    main()
