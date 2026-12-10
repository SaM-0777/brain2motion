import argparse
import json
import math
import os
import subprocess
import sys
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

    args = parser.parse_args()
    dataset_path = Path(args.dataset_path).resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    blend_path = Path(args.blend).resolve()
    if not blend_path.exists():
        raise FileNotFoundError(f"Blend file not found: {blend_path}")

    out_path = Path(args.out).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    info = json.loads((dataset_path / "meta" / "info.json").read_text())
    data = build(dataset_path, info, args.episode)

    npz_path = out_path / f"episode_{args.episode:06d}_motion.npz"
    np.savez(npz_path, **data)
    report(data)
    print(f"saved         {npz_path}")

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
