from collections.abc import Mapping, Sequence
from datetime import timezone
import json
from pathlib import Path
import re
from typing import TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from pynwb import NWBHDF5IO, NWBFile
from pynwb.behavior import SpatialSeries
from pynwb.ecephys import ElectricalSeries
from torch.utils.data import Dataset

BoolMask: TypeAlias = NDArray[np.bool_]
ChannelIndices: TypeAlias = NDArray[np.int64] | Sequence[int]
Sample: TypeAlias = tuple[NDArray[np.float32], NDArray[np.float32]]


def get_session_clock_offset(nwbfile: NWBFile) -> float:
    """
    Return D: UTC seconds-of-day of NWB session_start_time.
    """

    session_start = nwbfile.session_start_time
    if session_start.tzinfo is None:
        session_start = session_start.replace(tzinfo=timezone.utc)
    else:
        session_start = session_start.astimezone(timezone.utc)
    return (
        session_start.hour * 3600
        + session_start.minute * 60
        + session_start.second
        + session_start.microsecond / 1_000_000
    )


def get_aligned_sample(
    start_second: float,
    ecog_series: ElectricalSeries,
    pose_series: Mapping[str, SpatialSeries],
    channel_indices: ChannelIndices,
    keypoint_names: Sequence[str],
    session_offset: float,
    time_horizon_seconds: float = 1.0,
    ecog_mask: BoolMask | None = None,
    pose_mask: BoolMask | None = None,
) -> Sample | None:
    ecog_rate = int(ecog_series.rate)
    pose_rate = int(pose_series[keypoint_names[0]].rate)
    ecog_window_size = int(round(time_horizon_seconds * ecog_rate))
    pose_transition_count = int(round(time_horizon_seconds * pose_rate))
    if not np.isclose(
        ecog_window_size,
        time_horizon_seconds * ecog_rate,
    ):
        raise ValueError("Time horizon does not produce an integer ECoG sample count.")
    if not np.isclose(
        pose_transition_count,
        time_horizon_seconds * pose_rate,
    ):
        raise ValueError("Time horizon does not produce an integer pose-frame count.")
    ecog_start = int(round(start_second * ecog_rate))
    ecog_end = ecog_start + ecog_window_size
    if ecog_start < 0 or ecog_end > ecog_series.data.shape[0]:
        raise IndexError("ECoG interval is outside recording bounds.")
    pose_start_float = (session_offset + start_second) * pose_rate
    pose_start = int(round(pose_start_float))
    if not np.isclose(pose_start_float, pose_start, atol=1e-6):
        raise ValueError("Pose interval does not start on a frame boundary.")
    pose_end = pose_start + pose_transition_count + 1
    pose_frame_count = pose_series[keypoint_names[0]].data.shape[0]
    if pose_end > pose_frame_count:
        raise IndexError("Pose interval is outside recording bounds.")
    if ecog_mask is not None:
        ecog_validity = np.asarray(
            ecog_mask[ecog_start:ecog_end, :][:, channel_indices], dtype=bool
        )
        if not ecog_validity.all():
            return None
    if pose_mask is not None:
        pose_validity = np.asarray(pose_mask[pose_start:pose_end, :], dtype=bool)
        if not pose_validity.all():
            return None
    X = np.asarray(
        ecog_series.data[ecog_start:ecog_end, :][:, channel_indices], dtype=np.float32
    )
    positions = np.stack(
        [
            np.asarray(
                pose_series[name].data[pose_start:pose_end, :],
                dtype=np.float32,
            )
            for name in keypoint_names
        ],
        axis=1,
    )
    Y = np.diff(positions, axis=0)

    return X, Y


def build_valid_intervals(
    ecog_series: ElectricalSeries,
    channel_indices: ChannelIndices,
    session_offset: float,
    time_horizon_seconds: float = 1.0,
    ecog_rate: int = 500,
    pose_rate: int = 30,
    block_size_seconds: int = 60,
    ecog_mask: BoolMask | None = None,
    pose_mask: BoolMask | None = None,
) -> NDArray[np.int64]:
    """
    Find valid intervals of a configurable duration.

    An interval is valid only when:
      - All selected ECoG channels are valid throughout the interval.
      - All 9 pose markers are valid throughout the interval.

    Returns:
        np.ndarray: Starting times in seconds of valid intervals.
    """

    n_ecog_samples = ecog_series.data.shape[0]
    n_ecog_intervals = int(n_ecog_samples // (time_horizon_seconds * ecog_rate))
    n_pose_intervals = n_ecog_intervals
    if pose_mask is not None:
        n_pose_frames = pose_mask.shape[0]
        n_pose_intervals = int(
            (n_pose_frames - 1) // (time_horizon_seconds * pose_rate)
        )
    n_intervals = min(n_ecog_intervals, n_pose_intervals)
    interval_indices = np.arange(n_intervals, dtype=np.int64)
    interval_start_times = interval_indices * time_horizon_seconds
    ecog_starts = np.rint(interval_start_times * ecog_rate).astype(np.int64)
    pose_start_float = (session_offset + interval_start_times) * pose_rate
    pose_starts = np.rint(pose_start_float).astype(np.int64)
    if not np.allclose(pose_start_float, pose_starts, atol=1e-6):
        raise ValueError(
            "Some interval boundaries do not align with pose frames. "
            "Timestamp-based alignment is required."
        )
    ecog_window_size = int(round(time_horizon_seconds * ecog_rate))
    pose_transition_count = int(round(time_horizon_seconds * pose_rate))
    pose_window_size = pose_transition_count + 1
    pose_valid = np.ones(n_intervals, dtype=bool)
    if pose_mask is not None:
        pose_frame_valid = np.asarray(pose_mask, dtype=bool).all(axis=1)
        invalid_pose_prefix = np.concatenate(
            [
                np.array([0], dtype=np.int64),
                np.cumsum(~pose_frame_valid, dtype=np.int64),
            ]
        )
        pose_invalid_counts = (
            invalid_pose_prefix[pose_starts + pose_window_size]
            - invalid_pose_prefix[pose_starts]
        )
        pose_valid = pose_invalid_counts == 0

    ecog_valid = np.ones(n_intervals, dtype=bool)
    if ecog_mask is not None:
        intervals_per_block = max(1, int(block_size_seconds / time_horizon_seconds))
        for block_start in range(0, n_intervals, intervals_per_block):
            block_end = min(block_start + intervals_per_block, n_intervals)
            sample_start = ecog_starts[block_start]
            sample_end = ecog_starts[block_end - 1] + ecog_window_size
            mask_block = np.asarray(
                ecog_mask[sample_start:sample_end, :][:, channel_indices],
                dtype=bool,
            )
            mask_block = mask_block.reshape(
                block_end - block_start,
                ecog_window_size,
                len(channel_indices),
            )
            ecog_valid[block_start:block_end] = mask_block.all(axis=(1, 2))
            print(f"Scanned intervals: {block_end}/{n_intervals}")

    valid = ecog_valid & pose_valid
    valid_intervals = interval_indices[valid]

    return valid_intervals


class AJILE12Dataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        ecog_series: ElectricalSeries,
        electrode_positions: NDArray[np.float32],
        pose_series: Mapping[str, SpatialSeries],
        channel_indices: ChannelIndices,
        keypoint_names: Sequence[str],
        session_offset: float,
        valid_intervals: NDArray[np.int64] | Sequence[int],
        time_horizon_seconds: float = 1.0,
        ecog_mask: BoolMask | None = None,
        pose_mask: BoolMask | None = None,
    ) -> None:
        self.ecog_series = ecog_series
        self.electrode_positions = np.asarray(electrode_positions, dtype=np.float32)
        self.pose_series = pose_series
        self.ecog_mask = ecog_mask
        self.pose_mask = pose_mask
        self.channel_indices = np.asarray(
            channel_indices,
            dtype=np.int64,
        )
        self.keypoint_names = keypoint_names
        self.session_offset = session_offset
        self.valid_intervals = np.asarray(
            valid_intervals,
            dtype=np.int64,
        )
        self.time_horizon_seconds = time_horizon_seconds

    def __len__(self) -> int:
        return len(self.valid_intervals)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        interval_index = int(self.valid_intervals[index])
        start_second = interval_index * self.time_horizon_seconds
        sample = get_aligned_sample(
            start_second=start_second,
            ecog_series=self.ecog_series,
            pose_series=self.pose_series,
            ecog_mask=self.ecog_mask,
            pose_mask=self.pose_mask,
            channel_indices=self.channel_indices,
            keypoint_names=self.keypoint_names,
            session_offset=self.session_offset,
            time_horizon_seconds=self.time_horizon_seconds,
        )
        if sample is None:
            raise RuntimeError(
                f"Interval {interval_index} unexpectedly failed " "the validity checks."
            )
        X, Y = sample

        return (
            torch.from_numpy(X),
            torch.from_numpy(self.electrode_positions.copy()),
            torch.from_numpy(Y),
        )


def generate_metadata(data_path: Path):
    coordinate_columns = ["x", "y", "z"]
    nwb_files = sorted(data_path.rglob("*.nwb"))
    if not nwb_files:
        raise FileNotFoundError(f"No NWB files found in {data_path.resolve()}")

    all_positions = []
    participants = set()
    sessions = set()
    total_good = 0
    total_valid = 0

    for file_path in nwb_files:
        participant_match = re.search(r"(sub-[A-Za-z0-9]+)", file_path.name)
        session_match = re.search(r"(ses-[A-Za-z0-9]+)", file_path.name)

        if participant_match:
            participants.add(participant_match.group(1))
        if participant_match and session_match:
            sessions.add((participant_match.group(1), session_match.group(1)))

        with NWBHDF5IO(file_path, mode="r") as io:
            nwbfile = io.read()
            electrodes = nwbfile.electrodes.to_dataframe()

            if "good" not in electrodes.columns:
                print(f"Skipping {file_path.name}: missing 'good' column")
                continue

            good_mask = electrodes["good"].fillna(False).astype(bool)
            good_electrodes = electrodes.loc[good_mask]

            if not all(col in good_electrodes.columns for col in coordinate_columns):
                print(f"Skipping {file_path.name}: missing coordinate columns")
                continue

            positions = good_electrodes[coordinate_columns].to_numpy(dtype=np.float64)
            total_good += len(positions)
            valid_mask = np.isfinite(positions).all(axis=1)
            positions = positions[valid_mask]
            total_valid += len(positions)
            all_positions.append(positions)

    if not all_positions or total_valid == 0:
        raise ValueError("No valid good-electrode coordinates found")

    positions = np.concatenate(all_positions, axis=0)
    statistics = {
        "mean": positions.mean(axis=0),
        "min": positions.min(axis=0),
        "max": positions.max(axis=0),
        "std": positions.std(axis=0),
    }
    metadata = {
        "sessions": len(sessions),
        "participants": len(participants),
        "electrode_position": {
            name: {
                axis: round(float(values[i]), 3)
                for i, axis in enumerate(coordinate_columns)
            }
            for name, values in statistics.items()
        },
    }
    output_path = data_path / "metadata.json"
    output_path.write_text(json.dumps(metadata, indent=4) + "\n")

    print("\nDataset summary")
    print(f"Files found: {len(nwb_files)}")
    print(f"Participants: {len(participants)}")
    print(f"Sessions: {len(sessions)}")
    print(f"Good electrode records: {total_good}")
    print(f"Valid coordinate records: {total_valid}")
    print(f"Excluded invalid coordinates: {total_good - total_valid}")
    print(f"\nMetadata saved to: {output_path.resolve()}")

    return metadata


def load_dataset(data_path: str | Path):
    nwb_path = Path(data_path)
    data_dir = nwb_path.parent
    generate_metadata(data_dir)

    io = NWBHDF5IO(nwb_path, mode="r")
    nwbfile = io.read()
    if nwbfile is None:
        raise ValueError(f"")
    position = nwbfile.processing["behavior"].data_interfaces["Position"]
    pose_series = position.spatial_series
    keypoint_names = [
        "L_Ear",
        "L_Elbow",
        "L_Shoulder",
        "L_Wrist",
        "Nose",
        "R_Ear",
        "R_Elbow",
        "R_Shoulder",
        "R_Wrist",
    ]
    ecog_series = next(
        series
        for series in nwbfile.acquisition.values()
        if isinstance(series, ElectricalSeries)
    )
    electrodes_df = nwbfile.electrodes.to_dataframe()
    good_electrode_rows = np.flatnonzero(
        electrodes_df["good"].fillna(False).to_numpy(dtype=bool)
    )
    electrode_positions = electrodes_df.iloc[good_electrode_rows][
        ["x", "y", "z"]
    ].to_numpy(dtype=np.float32)
    channel_electrode_rows = np.asarray(
        ecog_series.electrodes.data[:],
        dtype=np.int64,
    )
    good_channel_indices = np.flatnonzero(
        np.isin(channel_electrode_rows, good_electrode_rows)
    )
    session_offset = get_session_clock_offset(nwbfile)
    valid_intervals = build_valid_intervals(
        ecog_series=ecog_series,
        ecog_mask=None,
        pose_mask=None,
        channel_indices=good_channel_indices,
        session_offset=session_offset,
    )
    dataset = AJILE12Dataset(
        ecog_series=ecog_series,
        electrode_positions=electrode_positions,
        pose_series=pose_series,
        ecog_mask=None,
        pose_mask=None,
        channel_indices=good_channel_indices,
        keypoint_names=keypoint_names,
        session_offset=session_offset,
        valid_intervals=valid_intervals,
    )

    return dataset, io
