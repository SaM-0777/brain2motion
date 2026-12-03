---
license: cc-by-nc-4.0
pipeline_tag: time-series-generation
tags:
  - eeg
  - imu
  - time-series
datasets:
  - ut-vision/EgoBrain-Mini
---

# brain2motion-nano

A 20.7M-parameter flow matching diffusion model that generates one second time horizon of IMU
delta at 200Hz conditioned on 32-channel EEG readings from four body-worn sensors: left wrist, left upper arm, right wrist, right upper arm.

## Model details

| | |
|---|---|
| Parameters | 20,717,592 |
| Weights | F32 |
| Architecture | conv EEG stem → joint transformer stack → linear head |
| EEG tokens | 50 per second (20 ms each), 32 channels |
| Motion tokens | 200 per second (5 ms each), 24 channels |
| Width / heads | 256 / 16 |
| Blocks | 2 EEG-only, 16 joint |
| Position | rotary embeddings on one shared time axis, θ = 100 |
| Conditioning | adaLN modulation of the motion stream by the flow time |
| Objective | rectified flow, velocity target `v = ε − y₀` |
| Sampling | Euler, 50 steps, output clipped at ±6 in standardised space |

The EEG is encoded once per window and its per-block keys and values are cached, so sampling costs one
EEG pass plus 50 motion passes regardless of how many windows you run.

## Quickstart

```bash
git clone https://github.com/brain2motion
cd brain2motion
git checkout feat/expt-1
uv sync

PYTHONPATH=src python -m brain2motion.inference \
    --model model.safetensors \
    --eeg eeg.npy \
    --output motion_delta.npy
```

`--eeg` accepts either a NumPy file of shape `(32, samples)` or a directory containing `eeg/clean.npy`.
EEG channels are expected z-scored per recording, as in the source dataset. The run is windowed at one
second, non-overlapping by default:

```bash
PYTHONPATH=src python -m brain2motion.inference \
    --model model.safetensors --eeg eeg.npy \
    --output motion_delta.parquet --format parquet \
    --steps 50 --hop 1.0 --batch-size 16 --device mps
```

| flag | meaning |
|---|---|
| `--model` | path to `model.safetensors` |
| `--eeg` | EEG file or segment directory |
| `--output` | destination path |
| `--format` | `npy` (default) or `parquet` |
| `--steps` | sampler steps, defaults to `sampling_steps` = 50 |
| `--hop` | window hop in seconds, default 1.0 |
| `--batch-size` | windows sampled per batch, default 8 |
| `--device` | `mps`, `cuda` or `cpu`; empty uses the checkpoint's own device |
| `--seed` | noise seed, default 0 |

## Output

`--format npy` writes a float32 array of shape `(windows, 200, 24)` in physical units — g for the twelve
acceleration columns and deg/s for the twelve gyro columns. `--format parquet` writes long format with
`start_sec`, `step` and the 24 channel columns, matching the column names in `target_stats.json`:

```
imu_1_AccX_g, imu_1_AccY_g, imu_1_AccZ_g, imu_1_GyroX_dps, imu_1_GyroY_dps, imu_1_GyroZ_dps,
imu_2_…, imu_3_…, imu_4_…
```

## Input domain

- 32 EEG channels on the source montage, 200 Hz, z-scored per recording.
- Four inertial sensors at the source placements: left wrist, left upper arm, right wrist, right upper arm.
- One-second windows; anything shorter than 200 samples is rejected, longer files are cut into windows.
- Outputs are in the sensor frame of those placements, in g and deg/s.
