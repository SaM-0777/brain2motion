import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def inspect_eeg(segment_dir: Path):
    eeg_dir = segment_dir / "eeg"
    eeg_path = eeg_dir / "clean.npy"
    meta_path = segment_dir / "meta.json"

    if not eeg_path.exists():
        raise FileNotFoundError(f"EEG file not found: {eeg_path}")

    # Load metadata if available.
    meta = {}
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)

    # Load EEG.
    eeg = np.load(eeg_path, mmap_mode="r")

    print("\n" + "=" * 70)
    print("EEG FILE INFORMATION")
    print("=" * 70)

    print(f"File:       {eeg_path}")
    print(f"Shape:      {eeg.shape}")
    print(f"Dimensions: {eeg.ndim}")
    print(f"Dtype:      {eeg.dtype}")
    print(f"File size:  {eeg_path.stat().st_size / (1024**2):.2f} MB")

    print("\n" + "=" * 70)
    print("SEGMENT METADATA")
    print("=" * 70)
    
    for key, value in meta.items():
        print(f"{key}: {value}")

    # Determine likely channel/time dimensions.
    if eeg.ndim != 2:
        raise ValueError(
            f"Expected a 2D EEG array, got shape {eeg.shape}"
        )
    
    print("\nAssuming layout: channels x time")
    n_channels, n_samples = eeg.shape

    fs = meta.get("eeg_hz", meta.get("eeg_sampling_rate", 200))
    fs = float(fs)

    duration = n_samples / fs
    
    print(f"Channels:  {n_channels}")
    print(f"Samples:   {n_samples}")
    print(f"Sampling rate used: {fs} Hz")
    print(f"Duration:  {duration:.3f} seconds")
    
    x = np.asarray(eeg, dtype=np.float64)
    
    print("\n" + "=" * 70)
    print("DATA QUALITY")
    print("=" * 70)

    print(f"NaN count:       {np.isnan(x).sum()}")
    print(f"+Inf count:      {np.isposinf(x).sum()}")
    print(f"-Inf count:      {np.isneginf(x).sum()}")
    print(f"Zero count:      {(x == 0).sum()}")
    print(f"Finite values:   {np.isfinite(x).sum()} / {x.size}")

    # Channel-level statistics.
    print("\n" + "=" * 70)
    print("CHANNEL STATISTICS")
    print("=" * 70)
    
    print(
        f"{'Channel':<10}"
        f"{'Mean':>12}"
        f"{'Std':>12}"
        f"{'Min':>12}"
        f"{'Max':>12}"
        f"{'RMS':>12}"
    )
    
    for i in range(n_channels):
        channel = x[i]
        finite = channel[np.isfinite(channel)]

        if len(finite) == 0:
            print(f"{i:<10} No finite values")
            continue

        mean = np.mean(finite)
        std = np.std(finite)
        minimum = np.min(finite)
        maximum = np.max(finite)
        rms = np.sqrt(np.mean(finite ** 2))

        print(
            f"{i:<10}"
            f"{mean:>12.5f}"
            f"{std:>12.5f}"
            f"{minimum:>12.5f}"
            f"{maximum:>12.5f}"
            f"{rms:>12.5f}"
        )
    
    print("\n" + "=" * 70)
    print("GLOBAL VALUE DISTRIBUTION")
    print("=" * 70)

    finite_values = x[np.isfinite(x)]

    if len(finite_values):
        for percentile in [0, 1, 5, 25, 50, 75, 95, 99, 100]:
            print(
                f"P{percentile:>3}: "
                f"{np.percentile(finite_values, percentile):.6f}"
            )

    # Plot a short segment from the beginning.
    plot_duration = min(5.0, duration)
    plot_samples = min(n_samples, int(plot_duration * fs))
    
    time = np.arange(plot_samples) / fs

    # Plot each channel separately with vertical offsets for readability.
    fig, axes = plt.subplots(
        n_channels,
        1,
        figsize=(15, max(8, n_channels * 1.3)),
        sharex=True,
    )

    if n_channels == 1:
        axes = [axes]
    
    for i, ax in enumerate(axes):
        ax.plot(time, x[i, :plot_samples], linewidth=0.5)
        ax.set_ylabel(f"Ch {i}", rotation=0, labelpad=25)
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle(f"EEG clean.npy — first {plot_duration:.1f} seconds")
    fig.tight_layout()

    waveform_path = segment_dir / "eeg_waveforms.png"
    fig.savefig(waveform_path, dpi=150)
    plt.close(fig)

    # Channel-wise standard deviation.
    channel_std = np.nanstd(x, axis=1)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(np.arange(n_channels), channel_std)
    ax.set_xlabel("Channel index")
    ax.set_ylabel("Standard deviation")
    ax.set_title("EEG channel-wise standard deviation")
    ax.grid(True, axis="y", alpha=0.25)

    stats_path = segment_dir / "eeg_channel_std.png"
    fig.tight_layout()
    fig.savefig(stats_path, dpi=150)
    plt.close(fig)

    # Distribution histogram.
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(finite_values, bins=150)
    ax.set_xlabel("EEG value")
    ax.set_ylabel("Count")
    ax.set_title("EEG amplitude distribution")
    ax.grid(True, alpha=0.25)

    histogram_path = segment_dir / "eeg_distribution.png"
    fig.tight_layout()
    fig.savefig(histogram_path, dpi=150)
    plt.close(fig)

    print("\n" + "=" * 70)
    print("PLOTS SAVED")
    print("=" * 70)
    print(waveform_path)
    print(stats_path)
    print(histogram_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "segment_dir",
        type=Path,
        help="Path to one EgoBrain-Mini segment directory",
    )
    args = parser.parse_args()

    inspect_eeg(args.segment_dir)
