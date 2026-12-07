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

PAIRS = {
    "L": ("upperarm01.L", "lowerarm01.L", "imu_2", "imu_1"),
    "R": ("upperarm01.R", "lowerarm01.R", "imu_4", "imu_3"),
}


def load(parquet, start=0.0, seconds=None):
    import json

    import pandas as pd

    parquet = Path(parquet)
    df = pd.read_parquet(parquet)
    hz = HZ
    meta = parquet.parent.parent / "meta.json"
    if meta.exists():
        hz = float(json.load(open(meta)).get("imu_hz") or HZ)

    span = float(df["ts"].max() - df["ts"].min()) - start
    if seconds is None or seconds > span:
        seconds = span
    t0 = df["ts"].min() + start
    n = int(round(seconds * HZ))
    grid = np.arange(n) / HZ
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
            out[:, k * 6 + c] = np.interp(grid, ts[keep], src[keep, c])
    return out


def respace(ts, hz):
    ts = np.asarray(ts, dtype=np.float64)
    out = ts.copy()
    starts = np.flatnonzero(np.r_[True, np.diff(ts) > 0])
    ends = np.r_[starts[1:], len(ts)]
    for a, b in zip(starts, ends):
        nxt = ts[b] if b < len(ts) else ts[a] + (b - a) / hz
        out[a:b] = ts[a] + (nxt - ts[a]) * np.arange(b - a) / (b - a)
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


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def elbow_angles(values):
    fused = {dev: madgwick(values[:, k * 6:(k + 1) * 6]) for k, dev in enumerate(DEVICES)}
    out = {}
    stats = {}
    for side, (_, _, dev_u, dev_w) in PAIRS.items():
        qu, qw = fused[dev_u], fused[dev_w]
        rel0 = qmul(qconj(qu[0]), qw[0])
        e = np.array([qmul(qmul(qconj(qu[i]), qw[i]), qconj(rel0)) for i in range(len(qu))])
        ang = 2.0 * np.degrees(np.arccos(np.clip(np.abs(e[:, 0]), -1.0, 1.0)))
        ax = e[:, 1:] / np.maximum(np.linalg.norm(e[:, 1:], axis=1, keepdims=True), 1e-9)
        m = ang > 10.0
        if m.sum() < 20:
            m = ang > 3.0
        ref = ax[m].mean(axis=0)
        ref = ref / np.linalg.norm(ref)
        sgn = np.sign(ax[m] @ ref)
        ax[m] = ax[m] * sgn[:, None]
        clean = ax[m].mean(axis=0)
        clean = clean / np.linalg.norm(clean)
        concord = float(np.median(np.abs(ax[m] @ clean)))
        out[side] = ang
        stats[side] = (concord, int(m.sum()), float(ang.max()))
    return out, stats


def bake(npz_path, out_blend, frames, render):
    import bpy
    from mathutils import Quaternion, Vector

    data = np.load(npz_path)
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    scene = bpy.context.scene

    hinge = {}
    for side, (upper, fore, _, _) in PAIRS.items():
        rest_u = arm.data.bones[upper].matrix_local.to_3x3()
        rest_f = arm.data.bones[fore].matrix_local.to_3x3()
        d_u = (arm.data.bones[upper].tail_local - arm.data.bones[upper].head_local).normalized()
        d_f = (arm.data.bones[fore].tail_local - arm.data.bones[fore].head_local).normalized()
        axis = d_u.cross(d_f)
        if axis.length < 1e-6:
            axis = Vector((1.0, 0.0, 0.0))
        axis.normalize()
        rest_angle = d_u.angle(d_f)
        rot = Quaternion(axis, math.radians(5.0))
        moved = rot.to_matrix() @ d_f
        if moved.angle(d_u) < rest_angle:
            axis = -axis
        hinge[side] = rest_f.to_quaternion().inverted() @ axis

    target = {"L": Vector((0.18, 0.05, -1.0)), "R": Vector((-0.18, 0.05, -1.0))}
    static_upper = {}
    for side, (upper, fore, _, _) in PAIRS.items():
        rest_u = arm.data.bones[upper].matrix_local.to_3x3()
        d_u = (arm.data.bones[upper].tail_local - arm.data.bones[upper].head_local).normalized()
        c = d_u.rotation_difference(target[side].normalized())
        rq = rest_u.to_quaternion()
        static_upper[side] = (upper, rq.inverted() @ c @ rq)

    for side, (upper, fore, _, _) in PAIRS.items():
        arm.pose.bones[upper].rotation_mode = "QUATERNION"
        arm.pose.bones[fore].rotation_mode = "QUATERNION"

    if arm.animation_data:
        arm.animation_data.action = None
    for old in list(bpy.data.actions):
        bpy.data.actions.remove(old)
    arm.animation_data_create()
    action = bpy.data.actions.new("RelativeArms")
    arm.animation_data.action = action

    n = len(data["angle_L"])
    for f in range(1, frames + 1):
        i = min(n - 1, max(0, int(round((f - 1) / FPS * HZ))))
        for side, (_, fore, _, _) in PAIRS.items():
            ang = math.radians(float(data[f"angle_{side}"][i]))
            upper, up_basis = static_upper[side]
            arm.pose.bones[upper].rotation_quaternion = up_basis
            arm.pose.bones[upper].keyframe_insert("rotation_quaternion", frame=f)
            pb = arm.pose.bones[fore]
            pb.rotation_quaternion = Quaternion(hinge[side], ang)
            pb.keyframe_insert("rotation_quaternion", frame=f)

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
        def start_play():
            try:
                screen = bpy.context.screen
                for area in screen.areas:
                    if area.type == "VIEW_3D":
                        with bpy.context.temp_override(screen=screen, area=area):
                            bpy.ops.screen.animation_play()
                        print("PLAYING via timeline", flush=True)
                        return None
            except Exception as exc:
                print("play operator failed:", exc, flush=True)

            def tick():
                sc = bpy.context.scene
                nxt = sc.frame_start if sc.frame_current >= sc.frame_end else sc.frame_current + 1
                sc.frame_set(nxt)
                return 1.0 / FPS

            bpy.app.timers.register(tick, first_interval=0.1)
            print("PLAYING via frame timer", flush=True)
            return None

        bpy.app.timers.register(start_play, first_interval=0.8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--name", default="relative_arm")
    parser.add_argument("--out", default=None)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    values = load(args.parquet, args.start, args.seconds)
    angles, stats = elbow_angles(values)
    for side, (concord, count, peak) in stats.items():
        print(f"ELBOW {side} hinge_concordance {concord:.3f} samples {count} peak {peak:.1f} deg")

    npz = out_dir / f"{args.name}.npz"
    np.savez(npz, angle_L=angles["L"], angle_R=angles["R"])
    blend = out_dir / f"{args.name}.blend"
    frames = int(round(len(values) / HZ * FPS))

    cmd = [BLENDER] + (["-b"] if args.render else []) + [
        str(TEMPLATE), "--python", str(Path(__file__).resolve()), "--",
        "--npz", str(npz), "--blend", str(blend), "--frames", str(frames),
        "--render", "1" if args.render else "0"]
    if args.render:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stderr[-2000:])
            raise SystemExit(result.returncode)
        if "Traceback" in result.stdout:
            print(result.stdout[-2000:])
            raise SystemExit("blender error")
        for line in result.stdout.splitlines():
            if line.startswith(("BAKED", "RENDERED")):
                print(line)
        print("blend", blend)
    else:
        subprocess.run(["pkill", "-f", "Blender.app.*animate_relative.py"], capture_output=True)
        log = out_dir / f"{args.name}.log"
        with open(log, "w") as fh:
            subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        print(f"opened in Blender, {frames} frames @ {FPS} fps")
        print(f"log: {log}  (if Blender shows nothing, check this file)")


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
