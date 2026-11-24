from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timezone
import json
from pathlib import Path
import re
from typing import TypeAlias

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from pynwb import NWBHDF5IO, NWBFile
from pynwb.behavior import SpatialSeries
from pynwb.ecephys import ElectricalSeries
from torch.utils.data import Dataset

BoolMask: TypeAlias = NDArray[np.bool_]
ChannelIndices: TypeAlias = NDArray[np.int64] | Sequence[int]
Sample: TypeAlias = tuple[NDArray[np.float32], NDArray[np.float32]]

POSITION_COLUMNS: tuple[str, str, str] = ("x", "y", "z")


@dataclass(frozen=True)
class StreamAlignment:
    """Where each stream starts on the recording's own clock, in seconds.

    ``starting_time`` is the NWB offset of sample 0 within the file's own
    timeline. Both streams carry their own value, so aligning them needs only
    the difference between the two -- never a wall-clock time of day.
    """

    ecog_rate: float
    pose_rate: float
    ecog_starting_time: float
    pose_starting_time: float
    ecog_samples: int
    pose_frames: int

    @property
    def ecog_span_seconds(self) -> float:
        return self.ecog_samples / self.ecog_rate

    @property
    def pose_span_seconds(self) -> float:
        return self.pose_frames / self.pose_rate

    def ecog_index(self, start_second: float) -> int:
        """First ECoG sample at ``start_second`` seconds into the series."""
        return int(round(start_second * self.ecog_rate))

    def pose_index(self, start_second: float) -> int:
        """First pose frame at ``start_second`` seconds into the ECoG series."""
        return int(round(self.pose_index_exact(start_second)))

    def pose_index_exact(self, start_second: float) -> float:
        return (
            self.ecog_starting_time + start_second - self.pose_starting_time
        ) * self.pose_rate


def get_session_clock_offset(nwbfile: NWBFile) -> float:
    """UTC seconds-of-day of ``session_start_time``.

    Time of day only. It is a de-identification artefact -- the released files
    were stripped of real dates and left inconsistent times behind, and three of
    the 55 sessions start mid-morning UTC rather than at midnight. It must never
    be used to index the pose stream; use :func:`align_streams` instead.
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


def align_streams(
    ecog_series: ElectricalSeries,
    pose_series: Mapping[str, SpatialSeries],
    keypoint_names: Sequence[str],
    source: str = "<nwb file>",
) -> StreamAlignment:
    """Check that the neural and pose streams share one clock, and describe it.

    Raises ``ValueError`` naming ``source`` when the streams disagree about how
    many keypoints exist, when the keypoints disagree with each other, when the
    two streams cover different durations, or when their start times are not a
    whole number of pose frames apart.
    """

    missing = [name for name in keypoint_names if name not in pose_series]
    if missing:
        raise ValueError(f"{source}: pose series missing keypoints {missing}.")

    ecog_rate = float(ecog_series.rate)
    ecog_samples = int(ecog_series.data.shape[0])
    if ecog_series.starting_time is None:
        raise ValueError(
            f"{source}: ECoG series has no starting_time (it uses timestamps)."
        )
    ecog_starting_time = float(ecog_series.starting_time)
    if ecog_rate <= 0:
        raise ValueError(f"{source}: non-positive ECoG rate {ecog_rate}.")

    starts, rates, frames = set(), set(), set()
    for name in keypoint_names:
        series = pose_series[name]
        if series.starting_time is None:
            raise ValueError(
                f"{source}: pose keypoint {name} has no starting_time (it uses timestamps)."
            )
        rates.add(round(float(series.rate), 9))
        starts.add(round(float(series.starting_time), 9))
        frames.add(int(series.data.shape[0]))
    if len(starts) != 1:
        raise ValueError(
            f"{source}: keypoints disagree on starting_time {sorted(starts)}."
        )
    if len(rates) != 1:
        raise ValueError(f"{source}: keypoints disagree on rate {sorted(rates)}.")
    if len(frames) != 1:
        raise ValueError(
            f"{source}: keypoints disagree on frame count {sorted(frames)}."
        )

    pose_rate = rates.pop()
    pose_starting_time = starts.pop()
    pose_frames = frames.pop()
    if pose_rate <= 0:
        raise ValueError(f"{source}: non-positive pose rate {pose_rate}.")

    alignment = StreamAlignment(
        ecog_rate=ecog_rate,
        pose_rate=pose_rate,
        ecog_starting_time=ecog_starting_time,
        pose_starting_time=pose_starting_time,
        ecog_samples=ecog_samples,
        pose_frames=pose_frames,
    )

    frame = 1.0 / pose_rate
    if abs(alignment.ecog_span_seconds - alignment.pose_span_seconds) > frame:
        raise ValueError(
            f"{source}: streams cover different durations, ECoG "
            f"{alignment.ecog_span_seconds:.3f}s vs pose "
            f"{alignment.pose_span_seconds:.3f}s."
        )
    lag_frames = (ecog_starting_time - pose_starting_time) * pose_rate
    if abs(lag_frames - round(lag_frames)) > 1e-6:
        raise ValueError(
            f"{source}: streams start {lag_frames:.6f} pose frames apart, which "
            "does not land on a frame boundary."
        )
    if alignment.pose_index(alignment.ecog_span_seconds - frame) + 1 > pose_frames:
        raise ValueError(
            f"{source}: pose stream ends before the ECoG stream does "
            f"({pose_frames} frames available)."
        )

    return alignment


def get_aligned_sample(
    start_second: float,
    ecog_series: ElectricalSeries,
    pose_series: Mapping[str, SpatialSeries],
    channel_indices: ChannelIndices,
    keypoint_names: Sequence[str],
    alignment: StreamAlignment,
    time_horizon_seconds: float = 1.0,
    ecog_mask: BoolMask | None = None,
    pose_mask: BoolMask | None = None,
) -> Sample | None:
    ecog_rate = int(round(alignment.ecog_rate))
    pose_rate = int(round(alignment.pose_rate))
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
    ecog_start = alignment.ecog_index(start_second)
    ecog_end = ecog_start + ecog_window_size
    if ecog_start < 0 or ecog_end > ecog_series.data.shape[0]:
        raise IndexError("ECoG interval is outside recording bounds.")
    pose_start_float = alignment.pose_index_exact(start_second)
    pose_start = int(round(pose_start_float))
    if not np.isclose(pose_start_float, pose_start, atol=1e-6):
        raise ValueError("Pose interval does not start on a frame boundary.")
    pose_end = pose_start + pose_transition_count + 1
    pose_frame_count = pose_series[keypoint_names[0]].data.shape[0]
    if pose_start < 0 or pose_end > pose_frame_count:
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
    alignment: StreamAlignment,
    time_horizon_seconds: float = 1.0,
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

    ecog_rate = int(round(alignment.ecog_rate))
    pose_rate = int(round(alignment.pose_rate))
    n_ecog_samples = ecog_series.data.shape[0]
    n_ecog_intervals = int(n_ecog_samples // (time_horizon_seconds * ecog_rate))
    n_pose_intervals = int(
        (alignment.pose_frames - 1) // (time_horizon_seconds * pose_rate)
    )
    n_intervals = min(n_ecog_intervals, n_pose_intervals)
    interval_indices = np.arange(n_intervals, dtype=np.int64)
    interval_start_times = interval_indices * time_horizon_seconds
    ecog_starts = np.rint(interval_start_times * ecog_rate).astype(np.int64)
    pose_start_float = np.array(
        [alignment.pose_index_exact(float(t)) for t in interval_start_times],
        dtype=np.float64,
    )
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
        channel_mean: NDArray[np.float32],
        channel_std: NDArray[np.float32],
        keypoint_names: Sequence[str],
        alignment: StreamAlignment,
        valid_intervals: NDArray[np.int64] | Sequence[int],
        time_horizon_seconds: float = 1.0,
        ecog_mask: BoolMask | None = None,
        pose_mask: BoolMask | None = None,
    ) -> None:
        self.ecog_series = ecog_series
        self.electrode_positions = torch.from_numpy(
            np.array(electrode_positions, dtype=np.float32)
        )
        self.pose_series = pose_series
        self.ecog_mask = ecog_mask
        self.pose_mask = pose_mask
        self.channel_indices = np.asarray(
            channel_indices,
            dtype=np.int64,
        )
        self.channel_mean = torch.from_numpy(np.array(channel_mean, dtype=np.float32))
        self.channel_std = torch.from_numpy(
            np.maximum(np.array(channel_std, dtype=np.float32), 1.0)
        )
        self.keypoint_names = keypoint_names
        self.alignment = alignment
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
            alignment=self.alignment,
            time_horizon_seconds=self.time_horizon_seconds,
        )
        if sample is None:
            raise RuntimeError(
                f"Interval {interval_index} unexpectedly failed " "the validity checks."
            )
        X, Y = sample
        X = (X - self.channel_mean.numpy()) / self.channel_std.numpy()
        X = X.astype(np.float32, copy=False)

        return (
            torch.from_numpy(X),
            self.electrode_positions,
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


def select_channel_positions(
    electrodes_df: pd.DataFrame,
    channel_electrode_rows: NDArray[np.int64],
    good_channel_indices: NDArray[np.int64],
    channel_count: int,
) -> NDArray[np.float32]:
    if channel_electrode_rows.shape[0] != channel_count:
        raise ValueError(
            "Electrode mapping length does not match the electrical series: "
            f"{channel_electrode_rows.shape[0]} mapped rows for "
            f"{channel_count} recording columns."
        )
    if good_channel_indices.size == 0:
        raise ValueError("No good channels selected.")
    if good_channel_indices.min() < 0 or good_channel_indices.max() >= channel_count:
        raise IndexError(
            "Selected channel indices fall outside the recording: "
            f"[{good_channel_indices.min()}, {good_channel_indices.max()}] "
            f"for {channel_count} columns."
        )

    row_indices = channel_electrode_rows[good_channel_indices]
    positions = electrodes_df.iloc[row_indices][list(POSITION_COLUMNS)].to_numpy(
        dtype=np.float32
    )

    if positions.shape[0] != good_channel_indices.shape[0]:
        raise ValueError(
            "Position row count does not match the selected channel count: "
            f"{positions.shape[0]} positions for "
            f"{good_channel_indices.shape[0]} channels."
        )
    finite_rows = np.isfinite(positions).all(axis=1)
    if not finite_rows.all():
        missing = np.flatnonzero(~finite_rows)
        raise ValueError(
            f"{missing.size} selected channels have non-finite coordinates. "
            f"Recording columns {good_channel_indices[missing].tolist()} map to "
            f"electrode rows {row_indices[missing].tolist()}."
        )

    return positions


def load_channel_stats(
    metadata_path: Path,
    session_key: str,
    channel_indices: NDArray[np.int64],
    decimals: int = 4,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    payload = json.loads(Path(metadata_path).read_text())
    sessions = payload["sessions"]
    entry = sessions.get(session_key)
    if entry is None:
        matches = [k for k in sessions if k.split("/")[-1] == session_key]
        if len(matches) != 1:
            raise KeyError(
                f"{session_key} not found in {metadata_path}; re-run scripts/build_metadata.py"
            )
        entry = sessions[matches[0]]

    ecog = entry["ecog"]
    stored_indices = np.asarray(ecog["channel_indices"], dtype=np.int64)
    if not np.array_equal(stored_indices, np.asarray(channel_indices, dtype=np.int64)):
        raise ValueError(
            f"{session_key}: stored channel_indices do not match the recording. "
            f"Stored {stored_indices.size}, live {len(channel_indices)}. "
            "Re-run scripts/build_metadata.py."
        )

    mean = np.asarray(ecog["channel_mean"], dtype=np.float32)
    std = np.asarray(ecog["channel_std"], dtype=np.float32)
    if mean.size != std.size or mean.size != stored_indices.size:
        raise ValueError(f"{session_key}: channel_mean / channel_std length mismatch")
    return mean, std


def load_dataset(data_path: str | Path):
    nwb_path = Path(data_path)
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
    channel_electrode_rows = np.asarray(
        ecog_series.electrodes.data[:],
        dtype=np.int64,
    )
    good_channel_indices = np.flatnonzero(
        np.isin(channel_electrode_rows, good_electrode_rows)
    )
    electrode_positions = select_channel_positions(
        electrodes_df=electrodes_df,
        channel_electrode_rows=channel_electrode_rows,
        good_channel_indices=good_channel_indices,
        channel_count=int(ecog_series.data.shape[1]),
    )
    channel_mean, channel_std = load_channel_stats(
        metadata_path=nwb_path.parent / "metadata.json",
        channel_indices=good_channel_indices,
        session_key=nwb_path.stem,
    )
    alignment = align_streams(
        ecog_series=ecog_series,
        pose_series=pose_series,
        keypoint_names=keypoint_names,
        source=nwb_path.name,
    )
    valid_intervals = build_valid_intervals(
        ecog_series=ecog_series,
        ecog_mask=None,
        pose_mask=None,
        channel_indices=good_channel_indices,
        alignment=alignment,
    )
    dataset = AJILE12Dataset(
        ecog_series=ecog_series,
        electrode_positions=electrode_positions,
        pose_series=pose_series,
        ecog_mask=None,
        pose_mask=None,
        channel_indices=good_channel_indices,
        channel_mean=channel_mean,
        channel_std=channel_std,
        keypoint_names=keypoint_names,
        alignment=alignment,
        valid_intervals=valid_intervals,
    )

    return dataset, io
