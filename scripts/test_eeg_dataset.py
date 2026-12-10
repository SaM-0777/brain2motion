"""Checks the dataset against the raw files, independently of its own code.

Run from the project root:   .venv/bin/python test_dataset.py
Every check re-reads the parquet/npy itself, so a bug in the dataset's slicing
cannot hide behind it. All checks are read-only.
"""

import sys
import json
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ".")
import brain2motion.egobrain_mini.data as E

ROOT = "data"
HORIZON = 1.0
STRIDE = 1.0
KEEP = [c for c in range(len(E.FEATURES)) if c not in range(6, 9)]  # angles are unwrapped


def main():
    ds = E.EEGDataset(ROOT, horizon=HORIZON, stride=STRIDE, preload=True)
    n_eeg, n_imu = ds.n_eeg, ds.n_imu
    print(
        f"samples {len(ds)}   x (32,{n_eeg})   y ({n_imu},52)   memory {ds.nbytes()/1e9:.2f} GB\n"
    )

    by_seg = {}
    for i in range(len(ds)):
        by_seg.setdefault(ds.index[i]["dir"], []).append(i)

    # 1 ------------------------------------------------------------- shapes
    bad = sum(
        1
        for i in range(len(ds))
        if tuple(ds[i][0].shape) != (32, n_eeg)
        or tuple(ds[i][1].shape) != (n_imu, 52)
        or ds[i][0].dtype != torch.float32
    )
    print(f"[1] wrong shapes or dtypes: {bad}")

    # 2 ------------------------------------------- real copies, not views
    shared = sum(
        1
        for i in range(min(500, len(ds)))
        if ds.samples[i][0].base is not None or ds.samples[i][1].base is not None
    )
    print(f"[2] items still pointing into a segment array: {shared}")

    # 3 -------------------------------------- window length, from the files
    start_err, end_err, spans = [], [], []
    for seg_dir, idxs in by_seg.items():
        _, _, imu = E.load_segment(seg_dir)
        for i in idxs:
            a = ds.index[i]["start"]
            for dev in E.DEVICES:
                t = imu[dev][0]
                j = int(np.searchsorted(t, a))
                start_err.append(t[j] - a)
                end_err.append((t[j + n_imu - 1] - a) - HORIZON)
                spans.append(t[j + n_imu - 1] - t[j])
    start_err, end_err, spans = map(np.asarray, (start_err, end_err, spans))
    print(
        f"[3] first reading vs anchor      median {np.median(start_err)*1000:6.1f} ms  "
        f"p99 {np.percentile(start_err,99)*1000:6.1f} ms  max {np.abs(start_err).max()*1000:6.1f} ms"
    )
    print(
        f"    last reading vs anchor+{HORIZON:g}s median {np.median(end_err)*1000:6.1f} ms  "
        f"p99 {np.percentile(end_err,99)*1000:6.1f} ms  max {np.abs(end_err).max()*1000:6.1f} ms"
    )
    print(
        f"    readings span                median {np.median(spans):.4f} s  "
        f"min {spans.min():.4f}  max {spans.max():.4f}"
    )

    # 4 ------------------------------------------------------------- drift
    worst = (0.0, "", 0.0)
    for seg_dir, idxs in by_seg.items():
        _, _, imu = E.load_segment(seg_dir)
        a_list, off_list = [], []
        for i in idxs:
            a = ds.index[i]["start"]
            off_list.append(
                np.mean(
                    [imu[d][0][int(np.searchsorted(imu[d][0], a))] - a for d in E.DEVICES]
                )
            )
            a_list.append(a)
        if len(a_list) < 3:
            continue
        slope = np.polyfit(a_list, off_list, 1)[0]
        if abs(slope) > abs(worst[0]):
            worst = (slope, seg_dir.name, a_list[-1] - a_list[0])
    print(
        f"[4] drift, worst segment ({worst[1][-26:]}): {worst[0]*1000:+.3f} ms per second "
        f"= {abs(worst[0])*worst[2]*1000:.0f} ms over {worst[2]:.0f} s"
    )

    # 5 ---------------------------- independent lookup, pandas mask not searchsorted
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ds), 20, replace=False)
    mism, compared = 0, 0
    for i in pick:
        r = ds.index[i]
        meta = json.loads((r["dir"] / "meta.json").read_text())
        table = pd.read_parquet(
            r["dir"] / "imu" / E.IMU_FILE, columns=["device", "ts"] + E.FEATURES
        )
        _, y, _ = ds[i]
        for k, dev in enumerate(E.DEVICES):
            g = table[table.device == dev]
            mask = (g["ts"].to_numpy() - meta["start_ts"]) >= r["start"]
            ref = g[E.FEATURES].to_numpy(np.float32)[mask][:n_imu]
            got = y[:, k * len(E.FEATURES) : (k + 1) * len(E.FEATURES)].numpy()
            compared += 1
            if ref.shape != got.shape or not np.array_equal(ref[:, KEEP], got[:, KEEP]):
                mism += 1
    print(
        f"[5] sensor blocks disagreeing with a pandas-mask lookup: {mism} of {compared}"
    )

    # 6 ------------------------------------------------ EEG straight from the file
    bad = 0
    for i in pick:
        r = ds.index[i]
        eeg = np.load(r["dir"] / "eeg" / "clean.npy")
        c = int(round(r["start"] * E.EEG_HZ))
        if not np.array_equal(ds[i][0].numpy(), eeg[:, c : c + n_eeg]):
            bad += 1
    print(f"[6] EEG blocks disagreeing with clean.npy: {bad} of {len(pick)}")

    # 7 ------------------------------------------------------------ labels
    label_bad, per_seg = 0, {}
    for i in range(len(ds)):
        r = ds.index[i]
        meta = json.loads((r["dir"] / "meta.json").read_text())
        if int(ds[i][2]) != int(meta["action_class"]):
            label_bad += 1
        per_seg.setdefault(r["segment_id"], set()).add(r["label"])
    print(
        f"[7] wrong labels {label_bad}   segments with more than one label "
        f"{sum(1 for v in per_seg.values() if len(v) > 1)}"
    )

    # 8 ------------------------------------------------- grid and coverage
    grid_bad, tail = 0, []
    for seg_dir, idxs in by_seg.items():
        starts = [ds.index[i]["start"] for i in idxs]
        grid_bad += sum(
            1 for a, b in zip(starts, starts[1:]) if abs((b - a) - STRIDE) > 1e-9
        )
        dur = json.loads((seg_dir / "meta.json").read_text())["duration_sec"]
        tail.append(dur - (starts[-1] + HORIZON))
    print(
        f"[8] gaps or overlaps in the start grid {grid_bad}   uncovered tail "
        f"{min(tail):.2f}..{max(tail):.2f} s"
    )

    # 9 ------------------------------------------------------------ sanity
    nan = inf = 0
    for i in rng.choice(len(ds), 200, replace=False):
        x, y, _ = ds[i]
        nan += int(torch.isnan(x).sum() + torch.isnan(y).sum())
        inf += int(torch.isinf(x).sum() + torch.isinf(y).sum())
    print(f"[9] NaN {nan}   infinite {inf}")

    # 10 ---------------------- glue the windows back together, expect the original
    bad, secs = 0, []
    for seg_dir, idxs in by_seg.items():
        eeg = np.load(seg_dir / "eeg" / "clean.npy")
        rebuild = np.concatenate([ds[i][0].numpy() for i in idxs], axis=1)
        c0 = int(round(ds.index[idxs[0]]["start"] * E.EEG_HZ))
        ref = eeg[:, c0 : c0 + rebuild.shape[1]]
        secs.append(rebuild.shape[1] / E.EEG_HZ)
        if rebuild.shape != ref.shape or not np.array_equal(rebuild, ref):
            bad += 1
    print(
        f"[10] segments rebuilt from their windows and identical to clean.npy: "
        f"{len(by_seg)-bad} of {len(by_seg)}   ({min(secs):.0f}..{max(secs):.0f} s each)"
    )

    # 11 ------------------------- movement agreement (a hint, not a pass/fail test)
    corrs = []
    for seg_dir, idxs in by_seg.items():
        if len(idxs) < 10:
            continue
        e, m = [], []
        for i in idxs:
            x, y, _ = ds[i]
            e.append(float(x.abs().mean()))
            m.append(float(torch.sqrt((y[:, 3:6] ** 2).sum(dim=1)).mean()))
        corrs.append(np.corrcoef(e, m)[0, 1])
    corrs = np.asarray(corrs)
    print(
        f"[11] per-window movement EEG vs IMU: median {np.median(corrs):+.3f}  "
        f"worst {corrs.min():+.3f}"
    )


if __name__ == "__main__":
    main()
