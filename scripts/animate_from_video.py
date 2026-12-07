import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

FPS = 30
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).resolve().parent / "arm_rig_template.blend"

ARMS = {
    "L": {"upper": "upperarm01.L", "fore": "lowerarm01.L", "sign": 1.0},
    "R": {"upper": "upperarm01.R", "fore": "lowerarm01.R", "sign": -1.0},
}

CAM_HEIGHT = 1.545
CAM_FORWARD = 0.03
PITCH_DEG = 20.0


def cam_basis(pitch_deg=PITCH_DEG):
    p = math.radians(pitch_deg)
    forward = np.array([0.0, -math.cos(p), -math.sin(p)])
    right = np.array([-1.0, 0.0, 0.0])
    up = np.cross(right, forward)
    return forward, right, up / np.linalg.norm(up)


def detect(video, start, seconds, hfov_deg, distance, min_conf):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
    if not model.exists():
        raise SystemExit(f"missing model {model}")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)

    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=min_conf,
        min_tracking_confidence=min_conf)
    landmarker = vision.HandLandmarker.create_from_options(opts)

    hfov = math.radians(hfov_deg)
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * height / width)
    forward, right, up = cam_basis()
    origin = np.array([0.0, CAM_FORWARD, CAM_HEIGHT])

    n = int(round(seconds * FPS))
    out = {s: np.full((n, 3), np.nan) for s in ARMS}
    seen = {s: 0 for s in ARMS}

    t_end = start + seconds
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 - 1.0 / fps
        if t > t_end:
            break
        if t < start:
            continue
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = landmarker.detect_for_video(mp_img, int(max(0.0, t - start) * 1000))
        if not res.hand_landmarks:
            continue
        idx = min(n - 1, max(0, int(round((t - start) * FPS))))
        for lm in res.hand_landmarks:
            wx = lm[0].x
            wy = lm[0].y
            side = "L" if wx < 0.5 else "R"
            az = (wx - 0.5) * hfov
            el = (0.5 - wy) * vfov
            d = forward + right * math.tan(az) + up * math.tan(el)
            d = d / np.linalg.norm(d)
            out[side][idx] = origin + d * distance
            seen[side] += 1

    cap.release()
    landmarker.close()

    for s in ARMS:
        arr = out[s]
        good = ~np.isnan(arr[:, 0])
        if good.sum() < 3:
            print(f"WARN {s}: only {good.sum()} detections")
            continue
        frames = np.arange(n)
        for c in range(3):
            arr[:, c] = np.interp(frames, frames[good], arr[good, c])
        k = np.ones(5) / 5.0
        for c in range(3):
            padded = np.pad(arr[:, c], (2, 2), mode="edge")
            arr[:, c] = np.convolve(padded, k, mode="valid")
        out[s] = arr

    print(f"VIDEO {fps:.2f} fps {int(width)}x{int(height)} hfov {hfov_deg:.0f}deg "
          f"detections L={seen['L']} R={seen['R']} frames={n}")
    return out, n


def ik_arm(shoulder, target, l1, l2, pole):
    v = target - shoulder
    d = float(np.linalg.norm(v))
    d = min(max(d, abs(l1 - l2) + 1e-3), l1 + l2 - 1e-3)
    u = v / max(float(np.linalg.norm(v)), 1e-9)
    p = pole - float(pole @ u) * u
    pn = float(np.linalg.norm(p))
    if pn < 1e-6:
        p = np.array([0.0, 1.0, 0.0])
        p = p - float(p @ u) * u
        pn = float(np.linalg.norm(p))
    p = p / max(pn, 1e-9)
    cos_a = (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)
    cos_a = min(max(cos_a, -1.0), 1.0)
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    elbow = shoulder + l1 * (cos_a * u + sin_a * p)
    du = elbow - shoulder
    du = du / np.linalg.norm(du)
    df = target - elbow
    df = df / max(float(np.linalg.norm(df)), 1e-9)
    return du, df


def bake(npz_path, out_blend, frames, render):
    import bpy
    from mathutils import Quaternion, Vector

    data = np.load(npz_path)
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    scene = bpy.context.scene

    rest, rest_dir, shoulder, lengths = {}, {}, {}, {}
    for side, spec in ARMS.items():
        upper, fore = spec["upper"], spec["fore"]
        for b in (upper, fore):
            rest[b] = arm.data.bones[b].matrix_local.to_3x3()
            rest_dir[b] = (arm.data.bones[b].tail_local - arm.data.bones[b].head_local).normalized()
        shoulder[side] = np.array(arm.data.bones[upper].head_local)
        l1 = sum(arm.data.bones[b].length for b in (upper, f"upperarm02.{side}"))
        l2 = sum(arm.data.bones[b].length for b in (fore, f"lowerarm02.{side}"))
        lengths[side] = (l1, l2)

    for b in rest:
        arm.pose.bones[b].rotation_mode = "QUATERNION"

    if arm.animation_data:
        arm.animation_data.action = None
    for old in list(bpy.data.actions):
        bpy.data.actions.remove(old)
    arm.animation_data_create()
    action = bpy.data.actions.new("VideoArms")
    arm.animation_data.action = action

    n = len(data["wrist_L"])
    for f in range(1, frames + 1):
        i = min(n - 1, max(0, int(round((f - 1) / FPS * FPS))))
        for side, spec in ARMS.items():
            target = np.array(data[f"wrist_{side}"][i], dtype=np.float64)
            pole = np.array([0.22 * spec["sign"], -0.05, -1.0])
            l1, l2 = lengths[side]
            du, df = ik_arm(shoulder[side], target, l1, l2, pole)
            upper, fore = spec["upper"], spec["fore"]
            rest_u = rest[upper].to_quaternion()
            rest_f = rest[fore].to_quaternion()
            w_u = rest_dir[upper].rotation_difference(Vector(du.tolist())) @ rest_u
            w_f = rest_dir[fore].rotation_difference(Vector(df.tolist())) @ rest_f
            link = (rest[upper].inverted() @ rest[fore]).to_quaternion()
            arm.pose.bones[upper].rotation_quaternion = rest_u.inverted() @ w_u
            arm.pose.bones[fore].rotation_quaternion = link.inverted() @ w_u.inverted() @ w_f
            arm.pose.bones[upper].keyframe_insert("rotation_quaternion", frame=f)
            arm.pose.bones[fore].keyframe_insert("rotation_quaternion", frame=f)

    for curve in action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"

    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = frames
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"BAKED frames={frames}", flush=True)

    if render:
        scene.render.resolution_x = 900
        scene.render.resolution_y = 1126
        scene.eevee.taa_render_samples = 48
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.filepath = str(Path(out_blend).with_suffix(".mp4"))
        bpy.ops.render.render(animation=True)
        print("RENDERED", flush=True)
    else:
        def go():
            try:
                bpy.ops.screen.animation_play()
            except Exception:
                pass
            return None
        bpy.app.timers.register(go, first_interval=0.6)
        print("PLAYING", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--hfov", type=float, default=85.0)
    parser.add_argument("--distance", type=float, default=0.45)
    parser.add_argument("--min-conf", type=float, default=0.4)
    parser.add_argument("--name", default="video_arm")
    parser.add_argument("--out", default=None)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    video = Path(args.parquet).parent.parent / "video" / "ego.mp4"
    out_dir = Path(args.out) if args.out else ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    wrists, n = detect(video, args.start, args.seconds, args.hfov, args.distance, args.min_conf)
    npz = out_dir / f"{args.name}_wrists.npz"
    np.savez(npz, wrist_L=wrists["L"], wrist_R=wrists["R"])
    blend = out_dir / f"{args.name}.blend"

    cmd = [BLENDER] + (["-b"] if args.render else []) + [
        str(TEMPLATE), "--python", str(Path(__file__).resolve()), "--",
        "--npz", str(npz), "--blend", str(blend), "--frames", str(n),
        "--render", "1" if args.render else "0"]
    if args.render:
        result = subprocess.run(cmd, capture_output=True, text=True)
        for line in result.stdout.splitlines():
            if line.startswith(("BAKED", "RENDERED")):
                print(line)
        print("blend", blend)
    else:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("opened in Blender, playing", n, "frames")


def blender_entry():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz")
    parser.add_argument("--blend")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--render", type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    bake(args.npz, args.blend, args.frames, bool(args.render))


if __name__ == "__main__":
    try:
        import bpy
    except ImportError:
        main()
    else:
        blender_entry()
