import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

DEVICES = ("imu_1", "imu_2", "imu_3", "imu_4")
CHANNELS = ("AccX_g", "AccY_g", "AccZ_g", "GyroX_dps", "GyroY_dps", "GyroZ_dps")
HZ = 200.0
FPS = 30
BETA = 0.05
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).resolve().parent / "arm_rig_template.blend"

DRIVEN = {
    "upperarm01.L": ("imu_2", None),
    "lowerarm01.L": ("imu_1", "upperarm01.L"),
    "upperarm01.R": ("imu_4", None),
    "lowerarm01.R": ("imu_3", "upperarm01.R"),
}

BASE_DIR = {
    "upperarm01.L": (0.10, 0.18, -0.98),
    "lowerarm01.L": (0.15, -0.98, 0.00),
    "upperarm01.R": (-0.10, 0.18, -0.98),
    "lowerarm01.R": (-0.15, -0.98, 0.00),
}


def respace(ts, hz):
    ts = np.asarray(ts, dtype=np.float64)
    out = ts.copy()
    starts = np.flatnonzero(np.r_[True, np.diff(ts) > 0])
    ends = np.r_[starts[1:], len(ts)]
    for a, b in zip(starts, ends):
        nxt = ts[b] if b < len(ts) else ts[a] + (b - a) / hz
        out[a:b] = ts[a] + (nxt - ts[a]) * np.arange(b - a) / (b - a)
    return out


def load(parquet, start=0.0, seconds=None):
    import json

    import pandas as pd

    parquet = Path(parquet)
    df = pd.read_parquet(parquet)
    hz = HZ
    meta_path = parquet.parent.parent / "meta.json"
    if meta_path.exists():
        hz = float(json.load(open(meta_path)).get("imu_hz") or HZ)

    span = float(df["ts"].max() - df["ts"].min()) - start
    if seconds is None or seconds > span:
        seconds = span
    t0 = df["ts"].min() + start
    n = int(round(seconds * HZ))
    grid_t = np.arange(n) / HZ
    out = np.empty((n, len(DEVICES) * len(CHANNELS)))
    for k, dev in enumerate(DEVICES):
        g = df[df["device"] == dev].sort_values("ts", kind="stable")
        ts = g["ts"].to_numpy(np.float64)
        if np.any(np.diff(ts) <= 0):
            ts = respace(ts, hz)
        ts = ts - t0
        src = g[list(CHANNELS)].to_numpy(np.float64)
        keep = (ts >= 0.0) & (ts <= seconds)
        for c in range(len(CHANNELS)):
            out[:, k * len(CHANNELS) + c] = np.interp(grid_t, ts[keep], src[keep, c])
    return out


def rest_quat(acc, samples=100):
    a = acc[:min(len(acc), samples)].mean(axis=0)
    a = a / np.linalg.norm(a)
    v = np.cross(a, (0.0, 0.0, 1.0))
    c = float(a[2])
    if np.linalg.norm(v) < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0]) if c > 0 else np.array([0.0, 1.0, 0.0, 0.0])
    q = np.concatenate(([1.0 + c], v))
    return q / np.linalg.norm(q)


def madgwick(imu, beta=BETA):
    acc = imu[:, :3] / np.linalg.norm(imu[:, :3], axis=1, keepdims=True)
    gyr = np.deg2rad(imu[:, 3:])
    dt = 1.0 / HZ
    b = beta * dt
    w, x, y, z = (float(v) for v in rest_quat(acc))
    q = np.empty((len(acc), 4))
    q[0] = (w, x, y, z)
    for i in range(1, len(acc)):
        ax, ay, az = acc[i]
        gx, gy, gz = gyr[i]
        s0 = 4 * w * y * y + 2 * y * ax + 4 * w * x * x - 2 * x * ay
        s1 = (4 * x * z * z - 2 * z * ax + 4 * w * w * x - 2 * w * ay
              - 4 * x + 8 * x * x * x + 8 * x * y * y + 4 * x * az)
        s2 = (4 * w * w * y + 2 * w * ax + 4 * y * z * z - 2 * z * ay
              - 4 * y + 8 * y * x * x + 8 * y * y * y + 4 * y * az)
        s3 = 4 * x * x * z - 2 * x * ax + 4 * y * y * z - 2 * y * ay
        norm = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
        if norm > 0.0:
            s0, s1, s2, s3 = s0 / norm, s1 / norm, s2 / norm, s3 / norm
        w += 0.5 * dt * (-x * gx - y * gy - z * gz) - b * s0
        x += 0.5 * dt * (w * gx + y * gz - z * gy) - b * s1
        y += 0.5 * dt * (w * gy - x * gz + z * gx) - b * s2
        z += 0.5 * dt * (w * gz + x * gy - y * gx) - b * s3
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        q[i] = (w, x, y, z)
    return q


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def body_delta(q):
    ref = np.array([q[0, 0], -q[0, 1], -q[0, 2], -q[0, 3]])
    return np.array([quat_mul(ref, row) for row in q])


def compute(values):
    return {dev: madgwick(values[:, k * 6:(k + 1) * 6]) for k, dev in enumerate(DEVICES)}


def bake(npz_path, out_blend, out_video, frames, render):
    import bpy
    from mathutils import Quaternion, Vector

    data = np.load(npz_path)
    fused = {dev: data[f"q_{dev}"] for dev in DEVICES}
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]

    rest = {name: arm.data.bones[name].matrix_local.to_3x3() for name in DRIVEN}
    rest_dir = {name: (arm.data.bones[name].tail_local - arm.data.bones[name].head_local).normalized()
                for name in DRIVEN}

    for name in DRIVEN:
        arm.pose.bones[name].rotation_mode = "QUATERNION"

    if arm.animation_data:
        arm.animation_data.action = None
    for old in list(bpy.data.actions):
        bpy.data.actions.remove(old)
    arm.animation_data_create()
    action = bpy.data.actions.new("IMUArms")
    arm.animation_data.action = action

    axis = {}
    for side in ("L", "R"):
        upper = f"upperarm01.{side}"
        fore = f"lowerarm01.{side}"
        q0u = Quaternion(data[f"q_{DRIVEN[upper][0]}"][0].tolist())
        q0w = Quaternion(data[f"q_{DRIVEN[fore][0]}"][0].tolist())
        axis[upper] = (q0u.inverted() @ Vector(BASE_DIR[upper]).normalized()).normalized()
        axis[fore] = (q0w.inverted() @ Vector(BASE_DIR[fore]).normalized()).normalized()

    n = len(data[f"q_{DEVICES[0]}"])
    for f in range(1, frames + 1):
        i = min(n - 1, max(0, int(round((f - 1) / FPS * HZ))))
        for side in ("L", "R"):
            upper = f"upperarm01.{side}"
            fore = f"lowerarm01.{side}"
            qu = Quaternion(data[f"q_{DRIVEN[upper][0]}"][i].tolist())
            qw = Quaternion(data[f"q_{DRIVEN[fore][0]}"][i].tolist())
            d_u = (qu @ axis[upper]).normalized()
            d_f = (qw @ axis[fore]).normalized()
            rest_u = rest[upper].to_quaternion()
            rest_f = rest[fore].to_quaternion()
            w_u = rest_dir[upper].rotation_difference(d_u) @ rest_u
            w_f = rest_dir[fore].rotation_difference(d_f) @ rest_f
            link = (rest[upper].inverted() @ rest[fore]).to_quaternion()
            arm.pose.bones[upper].rotation_quaternion = rest_u.inverted() @ w_u
            arm.pose.bones[fore].rotation_quaternion = link.inverted() @ w_u.inverted() @ w_f
            arm.pose.bones[upper].keyframe_insert("rotation_quaternion", frame=f)
            arm.pose.bones[fore].keyframe_insert("rotation_quaternion", frame=f)

    for curve in action.fcurves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"

    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = frames
    scene.frame_set(1)

    if render:
        scene.render.resolution_x = 900
        scene.render.resolution_y = 1126
        scene.eevee.taa_render_samples = 48
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.filepath = str(out_video)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"BAKED frames={frames} action={action.name}", flush=True)
    if render:
        bpy.ops.render.render(animation=True)
        print("RENDERED", out_video, flush=True)
    else:
        def start_playback():
            try:
                bpy.ops.screen.animation_play()
            except Exception:
                pass
            return None

        bpy.app.timers.register(start_playback, first_interval=0.6)
        print("PLAYING in Blender", flush=True)


def animate(values, name="clip", out_dir=None, render=False):
    out_dir = Path(out_dir) if out_dir else ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / f"{name}_imu.npz"
    blend = out_dir / f"{name}_arm.blend"
    video = out_dir / f"{name}_arm.mp4"

    fused = compute(values)
    np.savez(npz, **{f"q_{dev}": fused[dev] for dev in DEVICES})

    frames = int(round(len(values) / HZ * FPS))
    cmd = [BLENDER] + (["-b"] if render else []) + [
        str(TEMPLATE), "--python", str(Path(__file__).resolve()), "--",
        "--npz", str(npz), "--blend", str(blend), "--video", str(video),
        "--frames", str(frames), "--render", "1" if render else "0"]

    if not render:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"samples": len(values), "frames": frames, "npz": npz, "blend": blend,
                "video": None, "log": ""}

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr[-2000:])
        raise SystemExit(result.returncode)

    errors = [line for line in result.stdout.splitlines() if line.startswith("Error")]
    if errors:
        print("\n".join(errors))
        raise SystemExit("blender error")

    if render and not (video.exists() and video.stat().st_size > 0):
        print(result.stdout[-3000:])
        raise SystemExit("render produced no video")

    return {"samples": len(values), "frames": frames, "npz": npz, "blend": blend,
            "video": video if render else None, "log": result.stdout}


def overlay_pip(video_path, parquet, start):
    ego = Path(parquet).parent.parent / "video" / "ego.mp4"
    if not ego.exists():
        print("no ego.mp4 found, skipping picture-in-picture")
        return
    video_path = Path(video_path)
    tmp = video_path.with_name(video_path.stem + "_full.mp4")
    video_path.replace(tmp)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width:format=duration", "-of", "csv=p=0", str(tmp)],
        capture_output=True, text=True)
    fields = [f for f in probe.stdout.replace(",", "\n").split() if f]
    width = int(float(fields[0])) if fields else 900
    try:
        dur = float(fields[-1])
    except ValueError:
        dur = 5.0
    pip_w = int(round(width * 0.30 / 2)) * 2
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-i", str(tmp),
           "-ss", f"{start:.3f}", "-i", str(ego),
           "-filter_complex",
           f"[1:v]scale={pip_w}:-2[pi];[0:v][pi]overlay=W-w-{int(width*0.03)}:{int(width*0.03)}:shortest=1",
           "-t", f"{dur:.3f}",
           "-c:v", "libx264", "-crf", "20", "-preset", "fast", "-pix_fmt", "yuv420p",
           str(video_path)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        video_path.write_bytes(tmp.read_bytes())
        print("pip failed:", out.stderr.strip()[-300:])
    else:
        tmp.unlink()
        print("picture-in-picture added from", ego.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--no-pip", action="store_true")
    args = parser.parse_args()

    values = load(args.parquet, args.start, args.seconds)
    name = args.name or Path(args.parquet).parent.parent.name
    out = animate(values, name=name, out_dir=args.out, render=args.render)

    if args.render and not args.no_pip and out["video"]:
        overlay_pip(out["video"], args.parquet, args.start)

    print(f"samples {out['samples']} @ {HZ:.0f} Hz -> {out['frames']} frames @ {FPS} fps")
    for line in out["log"].splitlines():
        if line.startswith(("AXIS", "BAKED", "RENDERED")):
            print(line)
    if args.render:
        print("blend", out["blend"])
        if out["video"]:
            print("video", out["video"], f"{out['video'].stat().st_size / 1e6:.1f} MB")
    else:
        print("opened in Blender, playing the timeline")


def blender_entry():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz")
    parser.add_argument("--blend")
    parser.add_argument("--video")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--render", type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    bake(args.npz, args.blend, args.video, args.frames, bool(args.render))


if __name__ == "__main__":
    try:
        import bpy
    except ImportError:
        main()
    else:
        blender_entry()
