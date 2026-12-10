from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from brain2motion.egobrain_mini.data import load_dataset


def analyze_electrode_positions(positions: torch.Tensor):
    positions = positions.detach().cpu().numpy()

    if positions.ndim == 3:
        positions = positions[0]

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"Expected [C, 3], got {positions.shape}")

    if not np.isfinite(positions).all():
        raise ValueError("Electrode coordinates contain NaN or infinite values")

    print(f"Number of electrodes: {len(positions)}")

    axes = ["X", "Y", "Z"]

    print(f"\n{'Axis':<8}{'Min':>12}{'Max':>12}{'Mean':>12}{'Std':>12}{'Range':>12}")

    for i, axis in enumerate(axes):
        values = positions[:, i]
        print(
            f"{axis:<8}{values.min():>12.3f}{values.max():>12.3f}"
            f"{values.mean():>12.3f}{values.std():>12.3f}{np.ptp(values):>12.3f}"
        )

    distances = np.linalg.norm(
        positions[:, None, :] - positions[None, :, :],
        axis=-1,
    )

    pairwise_distances = distances[np.triu_indices(len(positions), k=1)]
    nearest_distances = distances.copy()
    np.fill_diagonal(nearest_distances, np.inf)
    nearest_distances = nearest_distances.min(axis=1)

    percentiles = [10, 25, 50, 75, 90]

    print("\nPairwise distances (mm)")
    print(f"Minimum: {pairwise_distances.min():.3f}")
    print(f"Mean:    {pairwise_distances.mean():.3f}")
    print(f"Std:     {pairwise_distances.std():.3f}")
    print(f"Maximum: {pairwise_distances.max():.3f}")

    print("\nPairwise distance percentiles (mm)")

    for percentile in percentiles:
        value = np.percentile(pairwise_distances, percentile)
        print(f"{percentile:>3}th: {value:.3f}")

    print("\nNearest-neighbour distances (mm)")
    print(f"Minimum: {nearest_distances.min():.3f}")
    print(f"Median:  {np.median(nearest_distances):.3f}")
    print(f"Mean:    {nearest_distances.mean():.3f}")
    print(f"Maximum: {nearest_distances.max():.3f}")

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        s=45,
    )

    ax.set_xlabel("MNI X (mm)")
    ax.set_ylabel("MNI Y (mm)")
    ax.set_zlabel("MNI Z (mm)")
    ax.set_title("AJILE12 Electrode Distribution")
    ax.set_box_aspect(np.ptp(positions, axis=0))

    plt.tight_layout()
    plt.show()


nwb_path = Path("data/sub-01_ses-3_sample.nwb")
train_dataset, train_data_io = load_dataset(data_path=nwb_path)
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0,
)
_, electrode_positions, _ = next(iter(train_loader))
analyze_electrode_positions(electrode_positions)
