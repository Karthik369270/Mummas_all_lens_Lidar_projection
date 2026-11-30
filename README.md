# MUMMAS LiDAR ↔ 360 camera pipeline

Calibration of **LiDAR 1 (Velodyne VLP-16)** to the six fisheye lenses of an **Insta360 Pro 2**, and projection of the LiDAR onto
each lens's video and onto a stitched 360° video. MUMMAS project, IIT Madras.

Two commands:

| command | what it does |
|---|---|
| `mummas-calibrate` | board captures of one lens → LiDAR 1 to lens extrinsic (+ the scaled lens file) |
| `mummas-project lens` | LiDAR drawn on one lens's raw fisheye video (or stills) |
| `mummas-project stitched` | the six lenses stitched to a 360° equirectangular video with the LiDAR drawn on it, plus the one extrinsic for that panorama |
| `mummas-project lag` / `sync` | per-run timing: LiDAR–camera lag, and frame offsets between the six lens videos |

The finished calibration of all six lenses is in [`calibration/`](calibration/) and is used by default.

---

## Install

```powershell
git clone <this repo>
cd mummas-lidar-camera-pipeline
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-contrib-python
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -c "import cv2; print(hasattr(cv2,'omnidir'), hasattr(cv2,'aruco'))"
```
The last line must print `True True`. Install with `-e` from the clone: the commands read `calibration/` and `intrinsics_original/`
from the repo. For video output, put `ffmpeg` on PATH (`winget install Gyan.FFmpeg`); without it OpenCV writes larger mp4v files and
`--workers` is not available. After activating the venv (or using `.venv\Scripts\mummas-project.exe`) the two commands are on PATH.

## Conventions

- Extrinsic: `p_cam = R @ p_lidar + t`, JSON with `R` (3×3) and `t` (3).
- LiDAR frame: x forward, y left, z up (the decoded VLP-16 cloud). Camera: OpenCV axes (x right, y down, z forward).
- Lens frames are stored 3840 × 2880 landscape and used upright (portrait 2880 × 3840, rotated 90° counter-clockwise).
- Time: `lidar_time = video_time + lag`. LiDAR time counts from the pcap's first data packet, video time from the first frame.
- Only LiDAR 1 (source IP 192.168.11.201) is calibrated. The commands refuse a pcap from another sensor.

---

## 1. Calibrate a lens: `mummas-calibrate`

Input: a folder of static board captures of **one lens from one session** (`cam_s<id>.jpg` fisheye + `lidar_s<id>.npz` with `xyz_m`).
Board: 1400 × 1000 mm plate, four 240 mm holes, four ArUco markers (6×6 dictionary) – details in [docs/CALIBRATION_RECIPE.md](docs/CALIBRATION_RECIPE.md).

```powershell
mummas-calibrate --raw "F:\...\L1_lens4\raw" --lens 4 --out-dir runs\lens4
```

What it runs (the project's board scripts in `mummas_lidar_camera/board_scripts/`, unchanged, in the order used for lenses 2–6):

1. rectify with the original lens file (120°) and detect the board in camera and LiDAR;
2. **scale check**: the camera's board distance against the LiDAR range gives the focal scale λ (the original lens files were 3–30% off);
3. scaled lens file, rectify again, solve the rotation from the marker centres with the camera position fixed (`--cam-pos`);
4. fit the lens-edge term `c (1 + a θ²)` and refit the rotation for raw fisheye frames.

Outputs in `--out-dir`: `extrinsic_L1_lensN_rectified.json`, `extrinsic_L1_lensN_fisheye.json`, `lensN_scaled_lam<λ>_omni.json`,
`rectified_pinhole_fov<…>.yaml`, `debug_overlays/` (board outlines on every capture), `logs/`, `SUMMARY.md`.

Useful options:

| option | when |
|---|---|
| `--lidar-az 110:250` | the board was in a sector and the LiDAR board search locks onto another flat object elsewhere (lens 4 needed this) |
| `--edge -0.075` | the boards stayed near the lens axis, so the edge term cannot be measured: fix `a` (lens 4 borrowed lens 6's value) |
| `--lam 1.256` | skip the scale check and use a known λ |
| `--cam-pos x,y,z` | camera position in the LiDAR frame (default `0.035,0.461,0.225` m, measured from photos) |

Then **check on a street scene** – a low board residual does not prove the extrinsic:
`mummas-project lens --video … --pcap … --lens N --extrinsic runs\lensN\extrinsic_L1_lensN_fisheye.json --lag … --at 5,10,15`.
Poles and building edges at 10–20 m should sit under their LiDAR points.

## 2. Project on a lens video: `mummas-project lens`

```powershell
mummas-project lens --video "RUN\LENS1\video_lens1.mp4" --pcap "LIDAR1\l1_raw_….pcap" --lens 1 --lag 3.17 --at 10,20,30
mummas-project lens --video "RUN\LENS1\video_lens1.mp4" --pcap "LIDAR1\l1_raw_….pcap" --lens 1 --lag 3.17 --out lens1_lidar.mp4
```
Points are coloured by range (blue near, red far, `--max-range 40`). `--variant yawfix|fisheye|rectified` picks which extrinsic file
from `calibration/lensN/` (default `yawfix`, falling back per lens); `--extrinsic` / `--omni` take explicit files.

## 3. Project on the stitched 360° video: `mummas-project stitched`

```powershell
mummas-project stitched --run-dir "CAMERA\run_20260526_085347_7039" --pcap "LIDAR1\l1_raw_2026-05-26_08-53-47.pcap" --lag 3.17 --mark-blind --workers 4 --out stitched_lidar.mp4
```
- Stitches the **raw** fisheye frames with the calibrated lens models and extrinsics (no per-run tuning), so the panorama has a fixed
  geometry: a spherical camera at the camera body, image centre = LiDAR forward, left = LiDAR left.
- Writes `extrinsic_L1_stitched_equirect.json` next to the video: one `R`, `t` plus the equirectangular formula, valid for every frame.
  It is not valid for Insta360's own stitched video.
- `--mark-blind` hatches the directions LiDAR 1 cannot see because the rig blocks it (camera mast and LiDAR 2 at 74–108° to its
  left, the rear frame for the low rings). Missing points there are data loss, not a projection error.
- `--workers N` renders N chunks in parallel, each with its own copy of the maps and the LiDAR data (one worker: about 0.7 s per 4K frame; 4 workers did 52 s of video in about 10 min on a 16-core PC). `--no-lidar` stitches only.
  `--at 10,20` writes stills. `--width 1920` for a smaller video.

## 4. Timing for a new run: `lag` and `sync`

```powershell
mummas-project sync --run-dir "CAMERA\run_…"                                  # frame offsets of lenses 2-6 vs lens 1
mummas-project lag  --run-dir "CAMERA\run_…" --pcap "LIDAR1\l1_raw_….pcap"     # LiDAR-camera lag
```
`sync` correlates the camera shake seen by every lens (one rigid body). `lag` scores LiDAR vertical edges (poles, wall ends) against
image edges for each candidate lag. Both need the vehicle to move. Check the result with a still before rendering a long video.

---

## How good is the calibration

Measured on street clips (yaw, i.e. horizontal; how far LiDAR edges sit from image edges):

| lens | looks | horizontal error | trust for depth of a vehicle box |
|---|---|---|---|
| 1 | front left | 0.2° | to about 20–30 m |
| 6 | front right | within about 0.4° (yawfix) | to about 10–20 m |
| 5 | right side | within about 0.9° (yawfix) | to about 10 m |
| 4 | right rear | about 1–2° | to about 5–8 m, centre of the lens only |
| 2, 3 | left side, left rear | about 2–3° (uncertain: LiDAR 1 is mostly blind there) | to about 5 m |

The LiDAR's own range is accurate to about ±3 cm everywhere; the extrinsic only decides which pixels a point lands on.
**Not verified:** pitch (vertical error) on every lens; the lens edges beyond about 45° (lenses 2, 6), 25° (lens 4); per-lens camera
positions (lenses 2–6 share one photo-measured position). Details per lens: [calibration/README.md](calibration/README.md);
method, results and what failed: [docs/DETAILS.md](docs/DETAILS.md).

## Repository layout

```
mummas_lidar_camera/
  calibrate.py        mummas-calibrate
  project.py          mummas-project (lens, stitched, lag, sync)
  stitch.py           calibrated equirectangular stitcher, blind-zone mask
  lens.py             lens model (Mei + edge term), calibration loading, drawing
  lidar.py            VLP-16 pcap reading and decoding
  board_scripts/      the board calibration scripts (unchanged from the calibration repo; run by mummas-calibrate)
calibration/          final extrinsics and lens files, lens1..lens6 and stitched_equirect
intrinsics_original/  the original (unscaled) lens calibrations, input to mummas-calibrate
docs/                 the calibration recipe and the detailed write-up
```
