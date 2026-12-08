import argparse
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
ARMATURE_NAME = "Human.rig"
DEVICE_BONES = {
    "imu_2": "upperarm01.L",
    "imu_1": "lowerarm01.L",
    "imu_4": "upperarm01.R",
    "imu_3": "lowerarm01.R",
}


def read_parquet(file: Path):
    import pandas as pd

    return pd.read_parquet(file)


def keyframes(
    pose_bone,
    blender_quaternions: np.ndarray,
    times: np.ndarray,
    fps: int = 30,
):
    pose_bone.rotation_mode = "QUATERNION"
    for time, quat in zip(times, blender_quaternions):
        frame = round(time * fps) + 1
        pose_bone.rotation_quaternion = quat.tolist()
        pose_bone.keyframe_insert(
            data_path="rotation_quaternion",
            frame=frame,
            group=pose_bone.name,
        )


def save_rotations(
    df,
    out: Path,
    fps: int = 30,
    calibration_seconds: float = 20.0,
):
    from scipy.spatial.transform import Rotation

    data = {}
    for device in DEVICE_BONES.keys():
        imu_df = df[df["device"] == device].sort_values("ts").reset_index(drop=True)
        if imu_df.empty:
            raise ValueError(f"No data found for {device}")
        quaternions = imu_df[["QuatX", "QuatY", "QuatZ", "QuatW"]].to_numpy(
            dtype=np.float64
        )
        norms = np.linalg.norm(quaternions, axis=1)
        if np.any(norms < 1e-8):
            raise ValueError(f"Invalid zero quaternion in {device}")
        quaternions = quaternions / norms[:, None]
        timestamps = imu_df["ts"].to_numpy(dtype=np.float64)
        times = timestamps - timestamps[0]
        calibration_mask = times <= calibration_seconds
        calibration_quaternions = quaternions[calibration_mask]
        if len(calibration_quaternions) == 0:
            raise ValueError(f"No calibration samples found for {device}")
        calibration_rotations = Rotation.from_quat(calibration_quaternions)
        reference_rotation = calibration_rotations.mean()
        rotations = Rotation.from_quat(quaternions)
        relative_rotations = reference_rotation.inv() * rotations
        relative_quaternions = relative_rotations.as_quat()[:, [3, 0, 1, 2]]
        reference_xyzw = reference_rotation.as_quat()
        reference_wxyz = reference_xyzw[[3, 0, 1, 2]]
        data[f"q_{device}"] = relative_quaternions
        data[f"times_{device}"] = times
        data[f"reference_{device}_xyzw"] = reference_xyzw
        data[f"reference_{device}_wxyz"] = reference_wxyz
        data[f"calibration_samples_{device}"] = np.array(
            len(calibration_quaternions), dtype=np.int32
        )

    data["fps"] = np.array(fps, dtype=np.int16)
    data["calibration_seconds"] = np.array(calibration_seconds, dtype=np.float64)
    np.savez_compressed(out, **data)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet")
    parser.add_argument("--blend", default=str(ROOT / "outputs/arm_rig_template.blend"))
    parser.add_argument("--out", default=str(ROOT / "outputs"))
    parser.add_argument(
        "--calibration-seconds",
        type=float,
        default=20.0,
        help="Duration of initial calibration interval",
    )
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    out_path = Path(args.out).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    blend_path = Path(args.blend).resolve()
    if not blend_path.exists():
        raise FileNotFoundError(f"Blend file not found: {blend_path}")

    df = read_parquet(Path(args.parquet))
    npz_path = save_rotations(
        df, out_path / "rotations.npz", args.fps, args.calibration_seconds
    )

    command = [
        BLENDER,
        str(blend_path),
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--npz",
        str(npz_path),
    ]
    subprocess.run(command, check=True)


def blender_main():
    import bpy
    import sys
    from mathutils import Quaternion

    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    args = parser.parse_args(argv)

    data = np.load(args.npz)
    armature = bpy.data.objects.get(ARMATURE_NAME)
    if armature is None:
        raise ValueError(f"Armature not found: {ARMATURE_NAME}")
    if armature.type != "ARMATURE":
        raise TypeError(f"{ARMATURE_NAME} is not an armature")

    fps = int(data["fps"])
    scene = bpy.context.scene
    scene.render.fps = fps
    max_frame = 1

    def get_bone(name):
        pose_bone = armature.pose.bones.get(name)
        if pose_bone is None:
            raise ValueError(f"Bone not found: {name}")
        pose_bone.rotation_mode = "QUATERNION"
        return pose_bone

    def get_rest_rotation(bone_name):
        return armature.data.bones[bone_name].matrix_local.to_3x3().to_quaternion()

    def sample_quaternion(times, quaternions, time):
        if time <= times[0]:
            return Quaternion(quaternions[0].tolist())
        if time >= times[-1]:
            return Quaternion(quaternions[-1].tolist())
        index = np.searchsorted(times, time)
        t0 = times[index - 1]
        t1 = times[index]
        alpha = float((time - t0) / (t1 - t0))
        q0 = Quaternion(quaternions[index - 1].tolist())
        q1 = Quaternion(quaternions[index].tolist())
        return q0.slerp(q1, alpha)

    arms = [
        ("imu_2", "imu_1", "upperarm01.L", "lowerarm01.L"),
        ("imu_4", "imu_3", "upperarm01.R", "lowerarm01.R"),
    ]

    for upper_device, wrist_device, upper_name, forearm_name in arms:
        upper_bone = get_bone(upper_name)
        forearm_bone = get_bone(forearm_name)
        middle_name = "upperarm02.L" if upper_name.endswith(".L") else "upperarm02.R"
        middle_bone = get_bone(middle_name)
        middle_bone.rotation_quaternion = Quaternion((1, 0, 0, 0))
        middle_bone.keyframe_insert(
            data_path="rotation_quaternion", frame=1, group=middle_bone.name
        )
        upper_q = data[f"q_{upper_device}"]
        upper_times = data[f"times_{upper_device}"]
        wrist_q = data[f"q_{wrist_device}"]
        wrist_times = data[f"times_{wrist_device}"]
        rest_upper = get_rest_rotation(upper_name)
        rest_forearm = get_rest_rotation(forearm_name)
        rest_upper_inv = rest_upper.inverted()
        rest_forearm_inv = rest_forearm.inverted()

        for time, quat in zip(upper_times, upper_q):
            delta_upper = Quaternion(quat.tolist())
            frame = round(float(time) * fps) + 1
            max_frame = max(max_frame, frame)
            upper_bone.rotation_quaternion = delta_upper
            upper_bone.keyframe_insert(
                data_path="rotation_quaternion", frame=frame, group=upper_bone.name
            )

        for time, wrist_quat in zip(wrist_times, wrist_q):
            delta_upper = sample_quaternion(upper_times, upper_q, float(time))
            delta_forearm = Quaternion(wrist_quat.tolist())
            upper_armature_delta = rest_upper @ delta_upper @ rest_upper_inv
            forearm_armature_delta = rest_forearm @ delta_forearm @ rest_forearm_inv
            forearm_local_delta = (
                rest_forearm_inv
                @ upper_armature_delta.inverted()
                @ forearm_armature_delta
                @ rest_forearm
            )
            frame = round(float(time) * fps) + 1
            max_frame = max(max_frame, frame)
            forearm_bone.rotation_quaternion = forearm_local_delta
            forearm_bone.keyframe_insert(
                data_path="rotation_quaternion", frame=frame, group=forearm_bone.name
            )

        print(f"{upper_device} -> {upper_name}: " f"{len(upper_q)} keyframes")
        print(f"{wrist_device} -> {forearm_name}: " f"{len(wrist_q)} keyframes")

    # for device, bone_name in DEVICE_BONES.items():
    #    pose_bone = armature.pose.bones.get(bone_name)
    #    if pose_bone is None:
    #        raise ValueError(f"Bone not found: {bone_name}")
    #    quaternions = data[f"q_{device}"]
    #    times = data[f"times_{device}"]
    #    pose_bone.rotation_mode = "QUATERNION"
    #    for time, quat in zip(times, quaternions):
    #        frame = round(float(time) * fps) + 1
    #        max_frame = max(max_frame, frame)
    #        pose_bone.rotation_quaternion = Quaternion(quat.tolist())
    #        pose_bone.keyframe_insert(
    #            data_path="rotation_quaternion",
    #            frame=frame,
    #            group=pose_bone.name,
    #        )
    #    print(f"{device} -> {bone_name}: " f"{len(quaternions)} keyframes")
    scene.frame_start = 1
    scene.frame_end = max_frame
    scene.frame_set(1)
    print(f"Animation frame range: 1 - {max_frame}")
    data.close()


if __name__ == "__main__":
    try:
        import bpy  # pyright: ignore[reportMissingImports]
    except ImportError:
        main()
    else:
        blender_main()
