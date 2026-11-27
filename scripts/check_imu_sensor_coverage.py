from pathlib import Path
import argparse
import json
import sys

import pandas as pd

EXPECTED_DEVICES = ["imu_1", "imu_2", "imu_3", "imu_4"]


def inspect_sensor(df, device):
    """Get row count and timestamp boundaries for one sensor."""

    sensor = df[df["device"] == device].copy()

    if sensor.empty:
        return {
            "rows": 0,
            "valid_ts_rows": 0,
            "invalid_ts_rows": 0,
            "start_ts": None,
            "end_ts": None,
            "duration_sec": None,
        }

    sensor["ts"] = pd.to_numeric(sensor["ts"], errors="coerce")

    valid_ts = sensor["ts"].dropna()

    if valid_ts.empty:
        return {
            "rows": len(sensor),
            "valid_ts_rows": 0,
            "invalid_ts_rows": len(sensor),
            "start_ts": None,
            "end_ts": None,
            "duration_sec": None,
        }

    start_ts = float(valid_ts.min())
    end_ts = float(valid_ts.max())

    return {
        "rows": len(sensor),
        "valid_ts_rows": len(valid_ts),
        "invalid_ts_rows": len(sensor) - len(valid_ts),
        "start_ts": start_ts,
        "end_ts": end_ts,
        "duration_sec": end_ts - start_ts,
    }


def check_segment(
    imu_path,
    meta_path,
    boundary_tolerance,
):
    """Validate row counts and temporal coverage for one segment."""

    with open(meta_path, "r") as f:
        meta = json.load(f)

    df = pd.read_parquet(imu_path)

    required_columns = {"device", "ts"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns {missing_columns} in {imu_path}")

    sensor_results = {device: inspect_sensor(df, device) for device in EXPECTED_DEVICES}

    reference = sensor_results["imu_1"]

    if reference["rows"] == 0 or reference["start_ts"] is None:
        raise ValueError(f"imu_1 has no usable timestamps in {imu_path}")

    reference_rows = reference["rows"]
    reference_start = reference["start_ts"]
    reference_end = reference["end_ts"]

    segment_passed = True

    for device, result in sensor_results.items():

        # Same number of recorded rows as imu_1.
        row_count_match = result["rows"] == reference_rows

        # Sensor must cover the reference sensor's full time interval.
        # Small boundary differences are allowed.
        if result["start_ts"] is not None:
            covers_start = result["start_ts"] <= reference_start + boundary_tolerance

            covers_end = result["end_ts"] >= reference_end - boundary_tolerance
        else:
            covers_start = False
            covers_end = False

        temporal_coverage = covers_start and covers_end

        valid_timestamps = result["invalid_ts_rows"] == 0

        passed = row_count_match and temporal_coverage and valid_timestamps

        result.update(
            {
                "row_count_match": row_count_match,
                "covers_start": covers_start,
                "covers_end": covers_end,
                "temporal_coverage": temporal_coverage,
                "valid_timestamps": valid_timestamps,
                "passed": passed,
            }
        )

        if not passed:
            segment_passed = False

    return {
        "subject_id": meta.get("subject_id"),
        "segment_id": meta.get("segment_id", imu_path.parent.parent.name),
        "category": meta.get("category"),
        "imu_file": str(imu_path),
        "reference_rows": reference_rows,
        "reference_start_ts": reference_start,
        "reference_end_ts": reference_end,
        "reference_duration_sec": reference["duration_sec"],
        "passed": segment_passed,
        "sensors": sensor_results,
    }


def find_imu_files(root):
    """
    Find segment metadata and associated IMU files.

    Prefer imu_respaced.parquet. Fall back to imu.parquet
    only when the respaced file is unavailable.
    """

    segments = []

    for meta_path in sorted(root.glob("P00*/segments/**/meta.json")):
        segment_dir = meta_path.parent
        imu_dir = segment_dir / "imu"

        respaced_path = imu_dir / "imu_respaced.parquet"
        original_path = imu_dir / "imu.parquet"

        if respaced_path.exists():
            imu_path = respaced_path
        elif original_path.exists():
            imu_path = original_path
        else:
            continue

        segments.append((meta_path, imu_path))

    return segments


def make_csv_row(result):
    """Flatten one segment's results into a CSV row."""

    row = {
        "subject_id": result["subject_id"],
        "segment_id": result["segment_id"],
        "category": result["category"],
        "reference_rows": result["reference_rows"],
        "reference_start_ts": result["reference_start_ts"],
        "reference_end_ts": result["reference_end_ts"],
        "reference_duration_sec": result["reference_duration_sec"],
        "passed": result["passed"],
    }

    for device, sensor in result["sensors"].items():
        prefix = device

        row[f"{prefix}_rows"] = sensor["rows"]
        row[f"{prefix}_valid_ts_rows"] = sensor["valid_ts_rows"]
        row[f"{prefix}_invalid_ts_rows"] = sensor["invalid_ts_rows"]
        row[f"{prefix}_start_ts"] = sensor["start_ts"]
        row[f"{prefix}_end_ts"] = sensor["end_ts"]
        row[f"{prefix}_duration_sec"] = sensor["duration_sec"]
        row[f"{prefix}_row_count_match"] = sensor["row_count_match"]
        row[f"{prefix}_temporal_coverage"] = sensor["temporal_coverage"]
        row[f"{prefix}_passed"] = sensor["passed"]

    return row


def print_segment_report(result):
    status = "PASS" if result["passed"] else "FAIL"

    print(f"[{status}] {result['segment_id']}")
    print(f"       Reference rows: {result['reference_rows']}")
    print(f"       Reference duration: " f"{result['reference_duration_sec']:.3f} sec")

    for device, sensor in result["sensors"].items():

        row_status = "OK" if sensor["row_count_match"] else "MISMATCH"

        coverage_status = "OK" if sensor["temporal_coverage"] else "INCOMPLETE"

        print(
            f"       {device}: "
            f"{sensor['rows']} rows "
            f"[{row_status}], "
            f"coverage [{coverage_status}]"
        )

        if sensor["start_ts"] is not None:
            print(
                f"           Start: {sensor['start_ts']:.6f}, "
                f"End: {sensor['end_ts']:.6f}, "
                f"Duration: {sensor['duration_sec']:.3f}s"
            )

        if sensor["invalid_ts_rows"] > 0:
            print(f"           Invalid timestamps: " f"{sensor['invalid_ts_rows']}")


def main():
    parser = argparse.ArgumentParser(
        description=("Validate IMU sensor row counts and session coverage.")
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data"),
        help="Dataset root directory (default: data)",
    )

    parser.add_argument(
        "--boundary-tolerance",
        type=float,
        default=0.05,
        help=("Allowed boundary difference in seconds " "(default: 0.05)"),
    )

    args = parser.parse_args()

    root = args.root.resolve()

    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    if args.boundary_tolerance < 0:
        raise ValueError("Boundary tolerance cannot be negative.")

    segments = find_imu_files(root)

    print("=" * 75)
    print("IMU SENSOR ROW-COUNT AND COVERAGE VALIDATION")
    print("=" * 75)
    print(f"Dataset root: {root}")
    print(f"IMU files found: {len(segments)}")
    print(f"Expected devices: {EXPECTED_DEVICES}")
    print(f"Boundary tolerance: {args.boundary_tolerance}s")
    print("=" * 75)

    if not segments:
        print("No IMU files found.")
        sys.exit(1)

    results = []
    errors = []

    for meta_path, imu_path in segments:

        try:
            result = check_segment(
                imu_path=imu_path,
                meta_path=meta_path,
                boundary_tolerance=args.boundary_tolerance,
            )

            results.append(result)

            # Keep the previous behavior: task segments are
            # the primary validation population.
            if result["category"] == "task":
                print_segment_report(result)

        except Exception as e:
            errors.append(
                {
                    "segment_id": meta_path.parent.name,
                    "error": str(e),
                }
            )

            print(f"[ERROR] {meta_path.parent.name}: {e}")

    task_results = [result for result in results if result["category"] == "task"]

    passed = sum(result["passed"] for result in task_results)
    failed = len(task_results) - passed

    print("\n" + "=" * 75)
    print("FINAL SUMMARY")
    print("=" * 75)
    print(f"IMU files found:       {len(segments)}")
    print(f"Segments analyzed:     {len(results)}")
    print(f"Task segments:         {len(task_results)}")
    print(f"Passed:                {passed}")
    print(f"Failed:                {failed}")
    print(f"Errors:                {len(errors)}")

    if task_results:
        print(f"Pass rate:             " f"{passed / len(task_results) * 100:.2f}%")

    # Save task-level report.
    if task_results:
        rows = [make_csv_row(result) for result in task_results]

        output_path = root / "imu_sensor_coverage_summary.csv"

        pd.DataFrame(rows).to_csv(
            output_path,
            index=False,
        )

        print(f"\nCSV saved to: {output_path}")

    if errors:
        error_path = root / "imu_sensor_coverage_errors.csv"

        pd.DataFrame(errors).to_csv(
            error_path,
            index=False,
        )

        print(f"Errors saved to: {error_path}")

    print("=" * 75)


if __name__ == "__main__":
    main()
