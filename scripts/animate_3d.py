import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
ARMATURE_NAME = "Human.rig"
BLENDER_MODEL = (
    "/Users/sam/Desktop/projects/brain2motion/outputs/arm_rig_template.blend"
)
OUT = "/Users/sam/Desktop/projects/brain2motion/outputs"

POSE_COLUMNS = ("x", "y", "z", "roll", "pitch", "yaw")
TO_BLENDER = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
CHEST_BONE = "spine01"
HAND_BONE = "wrist"
SHOULDER_BONE = "upperarm01"
UPPER_SUB = "upperarm02"
LOWER_BONE = "lowerarm01"
LOWER_SUB = "lowerarm02"
ANCHOR_BONE = "spine05"
ANCHOR_FORWARD = 0.135
SIDES = ("L", "R")

INFER_STRIDE = 30
INFER_DRAWS = 4
SMOOTH_WINDOW = 7
SMOOTH_ORDER = 2


def episode_dir(root: Path, info: dict, episode_index: int) -> Path:
    chunk = episode_index // int(info["chunks_size"])
    template = info["index_path"].format(
        episode_chunk=chunk, episode_index=episode_index
    )
    return root / Path(template).parent


def load_master(ep_dir: Path) -> np.ndarray:
    import pandas as pd

    index = pd.read_parquet(ep_dir / "master_index.parquet")
    return index["timestamp"].to_numpy().astype(np.float64)


def load_pose(ep_dir: Path, name: str, times: np.ndarray) -> np.ndarray:
    import pandas as pd

    frame = pd.read_parquet(ep_dir / f"observation.{name}.parquet")
    stamp = frame["timestamp"].to_numpy()
    return np.stack(
        [np.interp(times, stamp, frame[col].to_numpy()) for col in POSE_COLUMNS],
        axis=1,
    )


def euler_to_matrix(rpy: np.ndarray) -> np.ndarray:
    r, p, y = np.radians(rpy).T
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    zero, one = np.zeros_like(r), np.ones_like(r)
    rx = np.stack([one, zero, zero, zero, cr, -sr, zero, sr, cr], -1).reshape(-1, 3, 3)
    ry = np.stack([cp, zero, sp, zero, one, zero, -sp, zero, cp], -1).reshape(-1, 3, 3)
    rz = np.stack([cy, -sy, zero, sy, cy, zero, zero, zero, one], -1).reshape(-1, 3, 3)
    return rz @ ry @ rx


def build(root: Path, info: dict, episode_index: int) -> dict:
    ep_dir = episode_dir(root, info, episode_index)
    times = load_master(ep_dir)

    chest = load_pose(ep_dir, "chest_pose", times)
    left = load_pose(ep_dir, "left_wrist_pose", times)
    right = load_pose(ep_dir, "right_wrist_pose", times)

    frame = euler_to_matrix(chest[:, 3:6])
    rot_rel = frame[0].T @ frame
    mount = frame[0]

    p_left = np.einsum("nji,nj->ni", frame, left[:, :3] - chest[:, :3]) @ mount.T
    p_right = np.einsum("nji,nj->ni", frame, right[:, :3] - chest[:, :3]) @ mount.T

    wrist_left = euler_to_matrix(left[:, 3:6])
    wrist_right = euler_to_matrix(right[:, 3:6])

    return {
        "R_rel": rot_rel,
        "Rh_L": wrist_left @ wrist_left[0].T,
        "Rh_R": wrist_right @ wrist_right[0].T,
        "dp_L": p_left - p_left[0],
        "dp_R": p_right - p_right[0],
        "p_rel_L": p_left,
        "p_rel_R": p_right,
        "times": times - times[0],
        "fps": np.float64(info["fps"]),
        "n_frames": np.int64(len(times)),
        "episode": np.int64(episode_index),
    }


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    return value.strip().lower() in ("1", "true", "yes", "y", "on")


def sixd_to_matrix(values: np.ndarray) -> np.ndarray:
    first = values[:, 0:3]
    second = values[:, 3:6]
    e1 = first / np.linalg.norm(first, axis=1, keepdims=True)
    e2 = second - (second * e1).sum(axis=1, keepdims=True) * e1
    e2 = e2 / np.linalg.norm(e2, axis=1, keepdims=True)
    return np.stack([e1, e2, np.cross(e1, e2)], axis=2)


def episode_dir_for(task_dir: Path, episode_index: int) -> Path:
    from brain2motion.humancoin.data import task_episodes

    name = f"episode_{episode_index:06d}"
    for path in task_episodes(task_dir):
        if path.name == name:
            return path
    raise FileNotFoundError(f"episode {episode_index} not found under {task_dir}")


def smooth_signal(values: np.ndarray, window: int) -> np.ndarray:
    if window < 5 or values.shape[0] <= window:
        return values

    from scipy.signal import savgol_filter

    order = min(SMOOTH_ORDER, window - 1)
    return savgol_filter(values, window, order, axis=0)


def smooth_rotation(values: np.ndarray, window: int) -> np.ndarray:
    if window < 5 or values.shape[0] <= window:
        return values

    from scipy.spatial.transform import Rotation

    quats = Rotation.from_matrix(values).as_quat()
    quats = quats * np.sign((quats * quats[0]).sum(axis=1))[:, None]
    quats = smooth_signal(quats, window)
    quats = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    return Rotation.from_quat(quats).as_matrix()


def load_model(checkpoint: Path, device: str, steps: int | None):
    import dataclasses

    from safetensors.torch import load_file

    from brain2motion.humancoin.config import Args
    from brain2motion.humancoin.model import Model

    state = json.loads(Path(checkpoint).with_suffix(".json").read_text())
    fields = {field.name for field in dataclasses.fields(Args)}
    saved = {key: value for key, value in state["args"].items() if key in fields}
    saved.update(device=device, dtype="fp32", log_wandb=False)
    if steps:
        saved["sampling_steps"] = int(steps)

    model = Model(Args(**saved))
    model.load_state_dict(load_file(str(checkpoint)))
    return model.to(device).eval(), saved["sampling_steps"]


def correlation(prediction: np.ndarray, truth: np.ndarray) -> float:
    centred_prediction = prediction - prediction.mean(axis=0)
    centred_truth = truth - truth.mean(axis=0)
    scale = np.sqrt(
        (centred_prediction**2).sum(axis=0) * (centred_truth**2).sum(axis=0)
    )
    valid = scale > 1e-12
    if not valid.any():
        return float("nan")
    values = (centred_prediction * centred_truth).sum(axis=0)
    return float((values[valid] / scale[valid]).mean())


def position_error(prediction: np.ndarray, truth: np.ndarray) -> tuple:
    error = np.linalg.norm(prediction - truth, axis=1)
    rmse = float(np.sqrt(np.mean(error**2)))
    return (
        rmse,
        float(error.min()),
        float(error.mean()),
        float(error.max()),
        correlation(prediction, truth),
    )


def rotation_error(prediction: np.ndarray, truth: np.ndarray) -> tuple:
    cosine = np.einsum("nij,nij->n", prediction, truth)
    angle = np.degrees(np.arccos(np.clip((cosine - 1.0) / 2.0, -1.0, 1.0)))
    flat_prediction = prediction.reshape(prediction.shape[0], -1)
    flat_truth = truth.reshape(truth.shape[0], -1)
    return (
        float(angle.min()),
        float(angle.mean()),
        float(angle.max()),
        correlation(flat_prediction, flat_truth),
    )


def compare(physical: np.ndarray, unsmoothed: np.ndarray, rotations: tuple, truth: np.ndarray) -> None:
    chest, hand_left, hand_right = rotations
    truth_chest = sixd_to_matrix(truth[:, 0:6])
    truth_left = sixd_to_matrix(truth[:, 9:15])
    truth_right = sixd_to_matrix(truth[:, 18:24])

    print(f"ground truth  {truth.shape[0]} frames · {truth.shape[1]} channels")
    for label, columns, predicted in (
        ("wrist left", slice(6, 9), physical[:, 6:9]),
        ("wrist right", slice(15, 18), physical[:, 15:18]),
    ):
        rmse, low, mean, high, score = position_error(predicted, truth[:, columns])
        print(
            f"{label:<13} rmse {rmse * 1000:6.1f} mm   error "
            f"min {low * 1000:6.1f}  mean {mean * 1000:6.1f}  max {high * 1000:6.1f} mm   "
            f"corr {score:5.2f}"
        )
    for label, predicted, reference in (
        ("hand left", hand_left, truth_left),
        ("hand right", hand_right, truth_right),
        ("chest", chest, truth_chest),
    ):
        low, mean, high, score = rotation_error(predicted, reference)
        print(
            f"{label:<13} angle min {low:6.1f}  mean {mean:6.1f}  max {high:6.1f} deg   "
            f"corr {score:5.2f}"
        )

    raw_rmse, _, _, _, raw_score = position_error(unsmoothed[:, 6:9], truth[:, 6:9])
    raw_angle = rotation_error(sixd_to_matrix(unsmoothed[:, 9:15]), truth_left)[1]
    final_rmse, _, _, _, final_score = position_error(physical[:, 6:9], truth[:, 6:9])
    final_angle = rotation_error(hand_left, truth_left)[1]
    reference_jerk = np.diff(truth[:, 6:9], n=2, axis=0).__pow__(2).mean()
    raw_jerk = np.diff(unsmoothed[:, 6:9], n=2, axis=0).__pow__(2).mean() / reference_jerk
    final_jerk = np.diff(physical[:, 6:9], n=2, axis=0).__pow__(2).mean() / reference_jerk
    print(
        f"{'smoothing':<13} wrist left rmse {raw_rmse * 1000:.1f} → {final_rmse * 1000:.1f} mm "
        f"(corr {raw_score:.2f} → {final_score:.2f})   "
        f"jerk {raw_jerk:.1f}x → {final_jerk:.1f}x   "
        f"hand left {raw_angle:.1f} → {final_angle:.1f} deg"
    )


def infer_motion(
    task_dir: Path,
    episode_index: int,
    checkpoint: Path,
    stats_path: Path,
    device: str,
    draws: int,
    steps: int | None,
    seed: int,
    smooth: int = SMOOTH_WINDOW,
) -> dict:
    import torch

    from brain2motion.humancoin.data import (
        EEG_HZ,
        MOTION_HZ,
        N_EEG,
        N_EEG_CONTEXT,
        STRIDE,
        load_episode,
        load_stats,
    )

    stats = load_stats(stats_path)
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["std"], dtype=np.float64)

    episode = load_episode(episode_dir_for(task_dir, episode_index))
    eeg = episode["eeg"]
    frames = int(episode["motion"].shape[0])

    model, sampling_steps = load_model(checkpoint, device, steps)
    held = int(model.num_context_motion_tokens)
    span_frames = int(model.num_target_motion_tokens)
    keep = min(INFER_STRIDE, span_frames)
    torch.manual_seed(seed)

    starts = list(range(0, frames - span_frames + 1, INFER_STRIDE))
    if not starts:
        starts = [0]
    if starts[-1] + span_frames < frames:
        starts.append(max(0, frames - span_frames))

    total = np.zeros((frames, len(mean)), dtype=np.float64)
    weight = np.zeros((frames, 1), dtype=np.float64)
    produced = None

    started = time.time()
    for index, start in enumerate(starts):
        offset = int(round(start * EEG_HZ / MOTION_HZ))
        offset = max(0, min(offset, eeg.shape[1] - (N_EEG_CONTEXT + N_EEG)))
        span = np.zeros((eeg.shape[0], N_EEG_CONTEXT + N_EEG), dtype=np.float32)
        begin = offset - N_EEG_CONTEXT
        if begin < 0:
            span[:, N_EEG_CONTEXT - offset :] = eeg[:, : offset + N_EEG]
        else:
            span[:, :] = eeg[:, begin : offset + N_EEG]

        batch = torch.from_numpy(span[None]).to(device)
        if produced is None:
            context = None
            context_mask = None
        else:
            tail = produced[max(0, produced.shape[0] - held) :]
            missing = held - tail.shape[0]
            if missing > 0:
                filler = np.random.randn(missing, tail.shape[1]).astype(np.float32)
                tail = np.concatenate([filler, tail], axis=0)
                context_mask = torch.zeros(1, held, dtype=torch.bool, device=device)
                context_mask[:, missing:] = True
            else:
                context_mask = None
            context = torch.from_numpy(tail[None]).to(device)

        with torch.no_grad():
            summed = model.sample(
                batch, context=context, context_mask=context_mask, steps=sampling_steps
            ).float()
            for _ in range(draws - 1):
                summed += model.sample(
                    batch,
                    context=context,
                    context_mask=context_mask,
                    steps=sampling_steps,
                ).float()

        generated = (summed / draws)[0][held:].cpu().numpy()
        take = keep if index + 1 < len(starts) else min(span_frames, frames - start)
        take = min(take, frames - start)
        total[start : start + take] += generated[:take]
        weight[start : start + take] += 1.0
        produced = (
            generated[:take]
            if produced is None
            else np.concatenate([produced, generated[:take]], axis=0)
        )

    uncovered = int((weight == 0).sum())
    physical = total / np.maximum(weight, 1e-9) * std + mean
    unsmoothed = physical.copy()
    elapsed = time.time() - started

    if smooth >= 5:
        physical[:, 6:9] = smooth_signal(physical[:, 6:9], smooth)
        physical[:, 15:18] = smooth_signal(physical[:, 15:18], smooth)

    chest = smooth_rotation(sixd_to_matrix(physical[:, 0:6]), smooth)
    hand_left = smooth_rotation(sixd_to_matrix(physical[:, 9:15]), smooth)
    hand_right = smooth_rotation(sixd_to_matrix(physical[:, 18:24]), smooth)

    print(
        f"inferred      {len(starts)} windows · {draws} draws · "
        f"{sampling_steps} steps · {elapsed:.1f}s on {device} · "
        f"context {N_EEG_CONTEXT / EEG_HZ:g}s held · stride {INFER_STRIDE} frames · "
        f"uncovered {uncovered} · savgol {smooth if smooth >= 5 else 'off'}"
    )

    truth = episode["motion"][:frames, : len(mean)].astype(np.float64)
    compare(physical, unsmoothed, (chest, hand_left, hand_right), truth)

    pos_left = physical[:, 6:9]
    pos_right = physical[:, 15:18]

    return {
        "R_rel": chest,
        "Rh_L": hand_left,
        "Rh_R": hand_right,
        "dp_L": pos_left - pos_left[0],
        "dp_R": pos_right - pos_right[0],
        "p_rel_L": pos_left,
        "p_rel_R": pos_right,
        "times": np.arange(frames) / MOTION_HZ,
        "fps": np.float64(MOTION_HZ),
        "n_frames": np.int64(frames),
        "episode": np.int64(episode_index),
    }


def report(data: dict) -> None:
    trace = np.trace(data["R_rel"], axis1=1, axis2=2)
    angle = np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
    print(f"frames        {int(data['n_frames'])} @ {float(data['fps']):.1f} fps")
    print(f"duration      {float(data['times'][-1]):.3f} s")
    print(
        f"chest rotation relative to frame 0:  "
        f"mean {angle.mean():.2f} deg  max {angle.max():.2f} deg"
    )
    for key in ("dp_L", "dp_R"):
        span = data[key].max(axis=0) - data[key].min(axis=0)
        print(
            f"{key} span       x {span[0]:.3f} m   y {span[1]:.3f} m   z {span[2]:.3f} m"
        )
    for key in ("R_rel", "dp_L", "dp_R"):
        print(f"{key:12s}  {data[key].shape}")


def launch(blend_path: Path, npz_path: Path) -> None:
    command = [
        BLENDER,
        str(blend_path),
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--npz",
        str(npz_path),
    ]
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")
    }
    subprocess.run(command, check=True, env=env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to the dataset directory",
    )
    parser.add_argument(
        "--blend",
        type=str,
        required=False,
        help="Path to .blend file",
        default=BLENDER_MODEL,
    )
    parser.add_argument(
        "--out",
        type=str,
        required=False,
        help="Path to keyframes output file",
        default=OUT,
    )
    parser.add_argument("--episode", type=int, required=False, default=0)
    parser.add_argument(
        "--infer",
        nargs="?",
        const=True,
        default=False,
        type=str_to_bool,
        help="Generate motion from EEG with the trained model instead of reading poses",
    )
    parser.add_argument("--repo", type=str, required=False, default=None)
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=False,
        default="checkpoints-humancoin/checkpoints-humancoin-20261220-1515/last.safetensors",
    )
    parser.add_argument(
        "--stats",
        type=str,
        required=False,
        default="checkpoints-humancoin/checkpoints-humancoin-20261220-1515/humancoin_target_stats.json",
    )
    parser.add_argument("--draws", type=int, required=False, default=INFER_DRAWS)
    parser.add_argument("--steps", type=int, required=False, default=None)
    parser.add_argument("--device", type=str, required=False, default="mps")
    parser.add_argument("--seed", type=int, required=False, default=0)
    parser.add_argument(
        "--smooth",
        type=int,
        required=False,
        default=SMOOTH_WINDOW,
        help="Savitzky-Golay window in frames applied to the inferred trajectory, 0 disables",
    )

    args = parser.parse_args()
    dataset_path = Path(args.dataset_path).resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    blend_path = Path(args.blend).resolve()
    if not blend_path.exists():
        raise FileNotFoundError(f"Blend file not found: {blend_path}")

    out_path = Path(args.out).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    if args.infer:
        task_dir = dataset_path
        if not (task_dir / "meta" / "info.json").is_file() and args.repo:
            task_dir = task_dir / args.repo
        if not (task_dir / "meta" / "info.json").is_file():
            raise FileNotFoundError(f"No meta/info.json under {task_dir}")

        data = infer_motion(
            task_dir,
            args.episode,
            Path(args.checkpoint).expanduser().resolve(),
            Path(args.stats).expanduser().resolve(),
            args.device,
            max(1, args.draws),
            args.steps,
            args.seed,
            max(0, args.smooth),
        )
        tag = "infer"
    else:
        info = json.loads((dataset_path / "meta" / "info.json").read_text())
        data = build(dataset_path, info, args.episode)
        tag = "motion"

    npz_path = out_path / f"episode_{args.episode:06d}_{tag}.npz"
    np.savez(npz_path, **data)
    report(data)
    print(f"saved         {npz_path}")
    sys.stdout.flush()

    launch(blend_path, npz_path)


def blender_main():
    import bpy
    from mathutils import Matrix, Vector

    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    args = parser.parse_args(argv)

    with np.load(args.npz) as handle:
        data = {key: np.asarray(handle[key]) for key in handle.files}

    rig = bpy.data.objects.get(ARMATURE_NAME)
    if rig is None or rig.type != "ARMATURE":
        raise RuntimeError(f"Armature not found: {ARMATURE_NAME}")

    scene = bpy.context.scene
    frames = int(data["n_frames"])
    scene.render.fps = int(round(float(data["fps"])))
    scene.frame_start = 1
    scene.frame_end = frames

    rot_rel = data["R_rel"]
    world = np.einsum("ij,njk,lk->nil", TO_BLENDER, rot_rel, TO_BLENDER)

    hand_rest = {}
    hands = {}
    rest = rig.matrix_world
    anchor = rest @ rig.data.bones[ANCHOR_BONE].head_local
    anchor = anchor + Vector((0.0, -ANCHOR_FORWARD, 0.0))

    for side in SIDES:
        rest_hand = rig.data.bones[f"{HAND_BONE}.{side}"].matrix_local.to_3x3()
        hand_rest[side] = rest_hand

        hand = bpy.data.objects.new(f"HAND_{side}", None)
        hand.empty_display_size = 0.02
        hand.rotation_mode = "QUATERNION"
        hand.rotation_quaternion = rest_hand.to_quaternion()
        scene.collection.objects.link(hand)
        hands[side] = hand

        hand_bone = rig.pose.bones[f"{HAND_BONE}.{side}"]
        hand_bone.rotation_mode = "QUATERNION"
        copy = hand_bone.constraints.new("COPY_ROTATION")
        copy.target = hand
        copy.target_space = "WORLD"
        copy.owner_space = "WORLD"

        for sub in (f"{UPPER_SUB}.{side}", f"{LOWER_SUB}.{side}"):
            rig.pose.bones[sub].rotation_quaternion = (1.0, 0.0, 0.0, 0.0)

    upper_len = rig.data.bones[f"{SHOULDER_BONE}.L"].length + rig.data.bones[
        f"{UPPER_SUB}.L"
    ].length
    lower_len = rig.data.bones[f"{LOWER_BONE}.L"].length + rig.data.bones[
        f"{LOWER_SUB}.L"
    ].length

    rest_dir = {}
    rest_rot = {}
    for side in SIDES:
        for name in (
            f"{SHOULDER_BONE}.{side}",
            f"{UPPER_SUB}.{side}",
            f"{LOWER_BONE}.{side}",
            f"{LOWER_SUB}.{side}",
        ):
            bone = rig.data.bones[name]
            rest_dir[name] = (bone.tail_local - bone.head_local).normalized()
            rest_rot[name] = bone.matrix_local.to_3x3()

    def aim(bone, direction):
        swing = rest_dir[bone.name].rotation_difference(direction.normalized())
        matrix = (swing.to_matrix() @ rest_rot[bone.name]).to_4x4()
        matrix.translation = bone.matrix.translation
        bone.matrix = matrix
        bpy.context.view_layer.update()

    spine = rig.pose.bones[CHEST_BONE]
    spine_rest = rig.data.bones[CHEST_BONE].matrix_local.to_3x3()
    spine_rest_inv = spine_rest.inverted()

    for index in range(frames):
        frame = index + 1
        rotation = Matrix(world[index].tolist())
        spine.rotation_quaternion = (
            spine_rest_inv @ rotation @ spine_rest
        ).to_quaternion()
        spine.keyframe_insert("rotation_quaternion", frame=frame)
        bpy.context.view_layer.update()

        for side in SIDES:
            sign = 1.0 if side == "L" else -1.0
            offset = TO_BLENDER @ (rot_rel[index] @ data[f"p_rel_{side}"][index])
            position = anchor + Vector(offset.tolist())

            upper = rig.pose.bones[f"{SHOULDER_BONE}.{side}"]
            upper_sub = rig.pose.bones[f"{UPPER_SUB}.{side}"]
            lower = rig.pose.bones[f"{LOWER_BONE}.{side}"]
            lower_sub = rig.pose.bones[f"{LOWER_SUB}.{side}"]
            shoulder = upper.head
            reach = position - shoulder
            span = min(reach.length, upper_len + lower_len - 1e-4)
            span = max(span, abs(upper_len - lower_len) + 1e-4)

            axis = reach.normalized()
            cosine = (upper_len**2 + span**2 - lower_len**2) / (2 * upper_len * span)
            alpha = math.acos(max(-1.0, min(1.0, cosine)))

            prefer = Vector((0.15 * sign, 0.25, -1.0))
            bend = prefer - axis * prefer.dot(axis)
            if bend.length < 1e-6:
                bend = Vector((0.0, 1.0, 0.0)) - axis * axis.y
            bend.normalize()

            elbow = shoulder + upper_len * (
                math.cos(alpha) * axis + math.sin(alpha) * bend
            )

            aim(upper, elbow - shoulder)
            aim(upper_sub, elbow - upper_sub.head)
            aim(lower, position - elbow)
            aim(lower_sub, position - lower_sub.head)
            for bone in (upper, upper_sub, lower, lower_sub):
                bone.keyframe_insert("rotation_quaternion", frame=frame)

            delta = data[f"Rh_{side}"][index]
            world_delta = Matrix(
                np.einsum("ij,jk,lk->il", TO_BLENDER, delta, TO_BLENDER).tolist()
            )
            hands[side].rotation_quaternion = (
                world_delta @ hand_rest[side]
            ).to_quaternion()
            hands[side].keyframe_insert("rotation_quaternion", frame=frame)

    scene.frame_set(1)

    print(f"rig           {rig.name}  bones {len(rig.data.bones)}")
    print(f"frames        {frames} @ {scene.render.fps} fps")
    print(f"chest bone    {CHEST_BONE} keyed on rotation_quaternion")
    print(f"arms          {SHOULDER_BONE} -> {LOWER_BONE}  analytic two-bone ik")
    print(f"hand bones    {HAND_BONE}.L / .R  driven by Rh_L / Rh_R")


if __name__ == "__main__":
    try:
        import bpy
    except ImportError:
        main()
    else:
        try:
            blender_main()
        except Exception:
            import traceback

            traceback.print_exc()
            sys.exit(1)
