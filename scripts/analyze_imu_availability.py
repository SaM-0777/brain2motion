from pathlib import Path
from collections import Counter

import pandas as pd
import json

DATA_ROOT = Path("data")
OUTPUT_DIR = Path("reports")

SENSOR_ORDER = ["imu_1", "imu_2", "imu_3", "imu_4"]


def sensor_sort_key(sensor):
    if sensor in SENSOR_ORDER:
        return SENSOR_ORDER.index(sensor)
    return len(SENSOR_ORDER), sensor


def analyze_segment(meta_path: Path):
    segment_dir = meta_path.parent

    imu_dir = segment_dir / "imu"

    respaced_path = imu_dir / "imu_respaced.parquet"
    original_path = imu_dir / "imu.parquet"

    # Prefer the respaced file, but fall back to the original.
    imu_path = respaced_path if respaced_path.exists() else original_path

    if not imu_path.exists():
        return None

    with open(meta_path, "r") as f:
        meta = json.load(f)

    df = pd.read_parquet(imu_path)

    if "device" not in df.columns:
        print(f"[WARN] Missing device column: {imu_path}")
        return None

    # Count rows for each device.
    device_counts = (
        df["device"].dropna().astype(str).str.strip().value_counts().to_dict()
    )

    sensors = sorted(
        [sensor for sensor, count in device_counts.items() if count > 0],
        key=sensor_sort_key,
    )

    if not sensors:
        return None

    subject_id = meta.get("subject_id", segment_dir.parent.parent.name)
    segment_id = meta.get("segment_id", segment_dir.name)

    result = {
        "subject_id": subject_id,
        "segment_id": segment_id,
        "category": meta.get("category"),
        "imu_file": imu_path.name,
        "sensor_configuration": ", ".join(sensors),
        "sensor_count": len(sensors),
        "total_imu_rows": sum(device_counts.values()),
    }

    for sensor in SENSOR_ORDER:
        result[f"{sensor}_rows"] = device_counts.get(sensor, 0)

    # Keep any additional device IDs visible too.
    for sensor in sensors:
        if sensor not in SENSOR_ORDER:
            result[f"{sensor}_rows"] = device_counts[sensor]

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    segment_reports = []

    subject_dirs = sorted(DATA_ROOT.glob("P00*"))

    if not subject_dirs:
        raise RuntimeError(f"No P00* subject folders found under {DATA_ROOT}")

    for subject_dir in subject_dirs:
        for meta_path in sorted(subject_dir.rglob("meta.json")):
            result = analyze_segment(meta_path)

            if result is not None:
                segment_reports.append(result)

    if not segment_reports:
        raise RuntimeError("No usable IMU segment files found.")

    details = pd.DataFrame(segment_reports)

    # Count segments for each sensor configuration.
    configuration_summary = (
        details.groupby("sensor_configuration")
        .size()
        .reset_index(name="number_of_segments")
        .sort_values("number_of_segments", ascending=False)
        .reset_index(drop=True)
    )

    # Count configurations separately for task segments.
    task_details = details[details["category"] == "task"]

    task_summary = (
        task_details.groupby("sensor_configuration")
        .size()
        .reset_index(name="number_of_segments")
        .sort_values("number_of_segments", ascending=False)
        .reset_index(drop=True)
    )

    # Save reports.
    details.to_csv(
        OUTPUT_DIR / "imu_availability_per_segment.csv",
        index=False,
    )

    configuration_summary.to_csv(
        OUTPUT_DIR / "imu_configuration_summary.csv",
        index=False,
    )

    task_summary.to_csv(
        OUTPUT_DIR / "imu_configuration_summary_tasks_only.csv",
        index=False,
    )

    # Print results.
    print("\n=== Dataset-wide IMU availability ===")
    print(f"Subjects scanned: {len(subject_dirs)}")
    print(f"Segments analyzed: {len(details)}")

    print("\n=== All segments ===")
    print(configuration_summary.to_string(index=False))

    print("\n=== Task segments only ===")
    print(task_summary.to_string(index=False))

    print("\n=== Sensor presence across all segments ===")

    for sensor in SENSOR_ORDER:
        count = (details[f"{sensor}_rows"] > 0).sum()
        print(
            f"{sensor}: {count}/{len(details)} segments "
            f"({count / len(details) * 100:.1f}%)"
        )

    print("\nReports saved under:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
