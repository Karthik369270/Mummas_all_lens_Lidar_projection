# LiDAR ↔ fisheye camera calibration: a reproducible recipe

Find the rotation and translation between a **16-beam LiDAR (Velodyne VLP-16)** and a **camera, including a 200° fisheye lens**, using one flat board with four markers and four holes, and check that the answer can be trusted.

This repository is the working pipeline from the MUMMAS project (IIT Madras). It was built because the usual hole-detection tools found nothing on a 16-beam sensor at range, and because the fisheye lens calibrations turned out to be wrong by up to 30%. The background, results and everything that failed are in **[DETAILS.md](DETAILS.md)**. This file is the how-to.

**What you get at the end:** `T_cam_from_lidar` (`p_cam = R·p_lidar + t`) as a JSON file, a corrected lens file, pictures showing LiDAR points on the camera image, and a set of checks that say how much to believe it.

**Tested on:** one setup (VLP-16 + one lens of an Insta360 Pro 2, board 5–10 m away, static captures). Other LiDARs, cameras and boards are *expected* to work with small edits (see [Adapting](#adapting-to-a-different-setup)) but have not been tried.

---

## The idea in one minute

```
board seen by BOTH sensors, at many positions
   camera : 4 ArUco markers  -> board pose (PnP)                    -> 4 plate corners in camera frame
   LiDAR  : board plane + a template of the plate WITH its 4 holes
            matched to the points ring by ring                      -> 4 plate corners in LiDAR frame
   pool the corners of all captures -> one rotation + translation (SVD / Kabsch)

then check it three independent ways, because a low fit error alone proves nothing:
   1. do camera and LiDAR agree on how far apart the board positions are?      (extrinsic-free)
   2. does the solved camera position match a tape measurement?
   3. do LiDAR points land on the right things in a scene you did not calibrate on?
```

The step that most setups skip, and that mattered most here: **check the lens calibration's scale with the LiDAR as a ruler** (Step 7). A fisheye model can fit its own chessboard images to under 1 px and still put objects 20–30% too close.

---

## What you need

| | |
|---|---|
| **LiDAR** | VLP-16 (the code assumes its 16 rings at −15°…+15°, 2° apart), mounted **level**, point clouds with `x y z intensity ring` |
| **Camera** | A lens model: OpenCV omnidirectional (`K`, `xi`, `D`) for a fisheye, or `fx fy cx cy` for a pinhole image. Photos taken at the same time as the LiDAR cloud |
| **Board** | Flat panel, 4 ArUco markers (6×6 dictionary) near the corners, 4 round holes. Ours: plate 1400 × 1000 mm, holes Ø240 mm at (±250, ±200) mm, markers centred at (±550, ±350) mm |
| **Tape measure** | For the board distance and for the camera's position relative to the LiDAR (±5 cm is enough) |
| **Software** | Python 3.11, `numpy`, `opencv-contrib-python` (plain `opencv-python` lacks `cv2.omnidir` and `cv2.aruco`), `scipy`, `matplotlib` |

---

## Step 0: set up

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-contrib-python
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import cv2; print(hasattr(cv2,'omnidir'), hasattr(cv2,'aruco'))"   # must print: True True
cd scripts
```
All scripts import each other by name, so **run everything from the `scripts` folder**. In PowerShell the line-continuation character is a backtick; one command per line is safest.

## Step 1: the board

Use any board with this layout, but then **edit the board constants at the top of `scripts/calibrate_board.py`**: `BOARD_W, BOARD_H`, `MARKER_XY` (marker centres, board frame, order top-left, top-right, bottom-left, bottom-right), `CORNERS_XY` (plate corners), `HOLES_XY`, `HOLE_R`. The marker dictionary is `DICT_6X6_250`; pass your marker ids with `--ids` (the solver labels the markers by their position in the image, so which id sits where does not matter).

Why holes at all: they pin the board's vertical position, the weakest axis for a 16-beam sensor (without them the vertical position is uncertain by about 14 cm). Why a plate with a *known size*: the LiDAR fit uses the whole plate's outline, so it does not need the holes to be resolved (see the table below).

## Step 2: capture

**Rules that came out of the failures**

* Capture camera and LiDAR at the same moment, with the vehicle/rig **standing still** (this avoids any timing offset).
* **Vary the board pose.** One pose for a whole session was the cause of every failed attempt before September. Six unknowns need varied geometry: in simulation, 1.0 cm and 0.18° with varied poses against 7.3 cm and 0.51° with one pose. Vary distance, yaw and pitch (±20–30°), some roll (±15°), height, and **where the board appears in the lens**.
* **Cover the whole lens.** All of our September data sat at one bearing (+29° to +36° off the lens axis), so the left half of the lens is unverified. Capture at the centre, a quarter of the way to each side, and near each edge.
* **Keep people out of the LiDAR cloud** (a stand is better than hand-holding; people held the board in our captures and polluted the clouds).
* **Keep the board inside the LiDAR's vertical field** (±15° around the sensor's height): at 2.5 m that is ±0.67 m.
* Measure the board distance with a tape and write it down; check one or two captures on site.

**Distance.** A VLP-16 resolves a 240 mm hole only within about 2.3 m, but our solver works without resolving them:

| Board distance | Rings crossing a 240 mm hole | Ring gap | Marker side in the photo (our lens) |
|---|---|---|---|
| 2 m | 3.4 | 7 cm | about 120 px |
| 3 m | 2.3 | 10.5 cm | about 80 px |
| 4 m | 1.7 | 14 cm | about 60 px |
| 5 m | 1.4 | 17.5 cm | about 50 px |
| 8 m | below 1 | 28 cm | about 30 px: the default detector's limit is about 29 px |
| 12 m | below 1 | 42 cm | about 20 px: about the smallest the relaxed detector read in a test |

Marker side in the photo ≈ central focal length × 0.2 m / distance; the column uses our lens's corrected central focal length (about 1229 px). Use your own lens's focal length *after* Step 7, not the uncorrected calibration value.

Recommended session (**our recommendation; not yet run by us**): board on a stand 2–2.5 m from the LiDAR, three captures at each of five positions across the lens, 15 or more captures per lens. What we actually did: 39 hand-held captures at about 5–10 m, which worked only thanks to the template match and left the lens poorly covered.

## Step 3: arrange the data

One folder per capture session, **never mix sessions in one folder** (a mixed folder cost us a whole withdrawn analysis).

```
<session>/raw/
    cam_s<id>.jpg        photo (the id must look like s + digits, e.g. s1790058998146; any timestamp works)
    lidar_s<id>.npz      cloud with keys:  xyz_m (N,3)  intensity (N)  ring (N)  distance_m (N)
```
Points with `distance_m` ≤ 0.1 are dropped. If your recorder produces something else, convert it to this layout (`ring` = 0…15 from the lowest to the highest beam; compute it from the elevation angle if your driver does not give it).

**Pinhole camera?** Skip Steps 4 and 5: put an undistorted image as `data/cam_s<id>.png` and the cloud as `data/cam_s<id>_pcd/lidar_s<id>.txt` (columns `x y z intensity ring`, whitespace separated), and pass your own `--fx --fy --cx --cy` in Steps 6–8.

## Step 4: the lens model (fisheye)

You need OpenCV omnidirectional parameters (`cv2.omnidir.calibrate` on chessboard images gives them). Save them as `intrinsics/<lens>_calibration_omni.json`:

```json
{ "K": [[1940.9, 0, 1523.6], [0, 1930.7, 2036.2], [0, 0, 1]],
  "D": [0, 0, -0.0333, -0.0298],
  "xi": 1.0545,
  "image_size": {"w": 2880, "h": 3840} }
```
`image_size` is the size of the images the model was calibrated on. Photos stored as the transpose (for example landscape 3840 × 2880 for a portrait 2880 × 3840 model) are rotated 90° counter-clockwise automatically (`--flip` rotates clockwise). Other sizes are skipped.

**Do not trust the focal length yet.** Our six lenses (same hardware) had central focal lengths `fx/(1+xi)` of 942, 966, 1200, 1029, 1016 and 920 px: a 1.30× spread, so at most one is right. Step 7 checks yours.

## Step 5: rectify and convert

```powershell
python prep_fastcalib.py --fastcalib . --src "<session>\raw" --omni ..\intrinsics\<lens>_calibration_omni.json --fov 120 --outdir data_first
```
This writes, in `data_first/`, `cam_s<id>.png` (a flat pinhole view of the fisheye photo), `cam_s<id>_pcd/lidar_s<id>.txt` and `camera_pinhole.yaml`. The pinhole focal length is `fx = (W/2) / tan(FOV/2)` with the principal point at the image centre. **The FOV must keep the whole board in view**: 88° cut off half of ours, 120° worked. Open one PNG and check that all four markers are complete and the horizon is straight. (`--fastcalib .` is only a place to look for a sample cloud; it is not needed any more.)

## Step 6: first solve

```powershell
python calibrate_board.py --data data_first --fx 831.4 --fy 831.4 --cx 1440 --cy 1920 --debug-dir cal_debug_first --out ..\results\first.json
```
Use the `fx` that `prep_fastcalib.py` printed (`[pinhole] fx=fy=…`) and `cx, cy` = half the image width and height. `--range-window` (default 2.2 m) is how far from the camera-measured board distance the LiDAR is searched: keep it wide on this first run, because a wrong lens scale makes the camera's distance wrong.

`--debug-dir` writes a picture per capture: look at them. Rings should run across the board with gaps where the holes are, and the red template should cover the data.

**Read the output in this order**

| Printed line | Healthy | Meaning if not |
|---|---|---|
| `N of M captures usable` and the reason per failure | most pass | Camera failures (markers not found, planar ambiguity): board too small or too far, or at the image edge. LiDAR failures: board too far, partly outside the LiDAR field, or wrong LiDAR frame |
| `distance between board positions, camera / LiDAR: median …` | **1.00 ± 0.03** | Far from 1: a scale problem on one side. Go to Step 7 |
| `free scale: s = …` | near 1 | Same |
| `angle between board normals, camera minus LiDAR` | median within a few degrees | One side misjudges the board's orientation (the camera's normal from four far markers is noisy; a few degrees is common) |
| residual in the CAMERA frame, by distance | no trend with distance | A residual that grows with distance, mostly in z, is a depth-scale error |
| `corner residual: median …` | below about 15 cm at 5–10 m (rings are 25–35 cm apart there) | Tens of cm and per-position patterns: Step 7 |

Our first run: 17 of 39 usable, ratio **0.834**, residual median 18.7 cm (max 40.2), camera 1.5 m from where it should be. That pattern means a lens-scale problem, not noise.

## Step 7: find and fix a wrong lens scale

Skip this step only if the ratio and free-scale above are within 3% of 1.

1. **Cache the detections** (also needs at least 4 usable captures):
   ```powershell
   python sweep_focal.py --data data_first --fx 831.4 --fy 831.4 --cx 1440 --cy 1920 --cache ..\results\sweep_cache.pkl
   ```
2. **Measure the camera's position in the LiDAR cloud's own axes**, in metres, to the lens you are calibrating (±5 cm is enough; a 5 cm error costs about 0.3° at 10–15 m). Use the cloud's axes, not the vehicle's: if you are unsure of the axis directions, check with the cloud which way +x and +y point. **Do not use a free translation instead:** a free translation slides the camera along the viewing direction and hides a depth error; that is exactly what happened to us.
3. **Range table.** Compare the camera's board distance with the LiDAR range seen from the camera position:
   ```powershell
   python drawing_check.py --cache ..\results\sweep_cache.pkl --cam-pos "<x>,<y>,<z>" --fx 831.4 --fy 831.4 --cx 1440 --cy 1920
   ```
   Section 1 prints, per capture, `camera PnP distance / LiDAR range`. A **constant ratio at all distances** (ours: 0.805, spread 0.79–0.82, from 5 to 8.3 m) means a pure scale error. Section 3 shows how much the answer depends on which side of the LiDAR the camera is, which matters when the board is to the side.
   *If the board's chords in the LiDAR picture are not as wide as the real board (ours: 1.41 m against 1.40 m), the LiDAR scale is the problem, not the lens: stop and fix that first.*
4. **Find the focal scale λ**, from the raw photos (this rebuilds the rectification with the focal scaled, so the markers stay detectable):
   ```powershell
   python focal_scale_test.py --src "<session>\raw" --omni ..\intrinsics\<lens>_calibration_omni.json --cache ..\results\sweep_cache.pkl --cam-pos "<x>,<y>,<z>" --fov 120
   ```
   It prints, for each λ, the median `camera / LiDAR` ratio and where it crosses 1.00. Ours: λ = 1.304, all 17 captures within 0.984–1.022 at that value. Use the same `--fov` as the first prep.
5. **Apply it:**
   ```powershell
   python scale_omni.py --omni ..\intrinsics\<lens>_calibration_omni.json --lam 1.304 --out ..\intrinsics\<lens>_scaled_omni.json
   ```
   This multiplies `fx` and `fy` only (`xi`, the principal point and `D` are untouched).
6. **Re-rectify.** A larger focal makes the board smaller in a fixed-FOV image, so narrow the FOV by the same factor to keep the markers detectable: `FOV_new = 2·atan( tan(FOV_old/2) / λ )` (120° and λ = 1.304 give 106°). Then run Step 5 again with the scaled file and `FOV_new`, and take the new `fx` from the printed `[pinhole]` line (1085.1 for ours).

**Caution.** λ is one factor for the whole lens, and it was validated only at the bearing of the board. If your captures cover several bearings, check the ratio at each (an angle-dependent error would show as a different λ per bearing). Also: λ is found with the LiDAR as the ruler, so some of the improvement is by construction; the tape-measured camera position and an unseen scene (Step 9) are the independent checks.

## Step 8: final solve

```powershell
python calibrate_board.py --data data_scaled --fx <new fx> --fy <new fx> --cx 1440 --cy 1920 --range-window 0.8 --debug-dir cal_debug --out ..\results\extrinsic_<lens>.json
```
`--range-window 0.8` is safe now that the camera distance is right, and it removes most wrong-object matches. The output file holds `T_cam_from_lidar`, `R`, `t`, euler angles, the camera position in the LiDAR frame, the bootstrap spread and the capture ids used. The bootstrap understates the real error by about 2×.

What our healthy result looked like: ratio 1.012, free scale 1.011, camera position within 8 cm sideways and 13 cm vertically of the tape/drawing value, residual median 12.9 cm with no distance trend, 19 of 39 captures used, board outlines 5–10 px apart in the picture.

## Step 9: verify (do not skip)

1. **Pictures on the calibration captures:**
   ```powershell
   python project_capture.py --data data_scaled --extrinsic ..\results\extrinsic_<lens>.json --fx <new fx> --fy <new fx> --cx 1440 --cy 1920 --out-dir proj_check
   ```
   `*_board.jpg`: green = the plate as the camera sees it, red = the plate from the LiDAR moved through your extrinsic. A rotation error of 1° is about `fx·π/180` pixels (19 px at fx = 1085), at any range. Ours: 5–10 px.
   `*_far.jpg`: do the LiDAR points of poles, car sides and facades sit on the same things in the image?
2. **A scene you did not calibrate on.** A stationary stretch of a recording works: `make_stop_capture.py` builds a capture folder from a pcap window and one video frame (`--rotate ccw` for a landscape video that must be rotated), then use `project_capture.py --no-board-check`. If you have two LiDARs, `lidar_pair_frame.py` finds the cloud's frame mapping without any camera (see DETAILS.md for how it was used, and `pcap_info.py` to tell which pcap is which sensor).
3. **A tape-measure test on your target** (a parked car at 10, 15 and 20 m). Use the snippet below and compare with the tape. We have not done this yet; it is the one number that tests the whole chain.
4. **A hold-out test**: solve without one board position and measure the error on it (an honest out-of-sample number; not scripted yet).

**Do not use `edge_alignment.py` as proof.** It gave no clear answer in two scenes (foliage, and a street with periodic hoardings).

## Step 10: use the extrinsic (object depth from a detector box)

Run the detector on the **same rectified images** the extrinsic was solved on (same lens file, same FOV, same rotation). The projection is the pinhole formula; the depth is the median of the LiDAR points inside a shrunk box:

```python
import json, numpy as np

ext = json.load(open("results/extrinsic_lens1_scaled_w08.json"))
R, t = np.array(ext["R"]), np.array(ext["t"])
fx = fy = 1085.1; cx, cy = 1440, 1920                 # the rectified image used for the solve

def lidar_to_pixels(P):                                # P: (N,3) points in the LiDAR cloud frame
    Pc = P @ R.T + t
    ok = Pc[:, 2] > 0.3
    u = np.full(len(P), np.nan); v = u.copy()
    u[ok] = fx * Pc[ok, 0] / Pc[ok, 2] + cx
    v[ok] = fy * Pc[ok, 1] / Pc[ok, 2] + cy
    return u, v, Pc[:, 2]

def box_depth(P, box, shrink=0.15, min_z=None):        # box = (x0, y0, x1, y1) in pixels
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, x1, y0, y1 = x0 + shrink*w, x1 - shrink*w, y0 + shrink*h, y1 - shrink*h
    u, v, z = lidar_to_pixels(P)
    inside = (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
    if min_z is not None:
        inside &= P[:, 2] > min_z                      # drop ground: z is up in the LiDAR frame
    n = int(inside.sum())
    if n < 5:
        return None, n
    return float(np.median(z[inside])), float(np.median(np.linalg.norm(P[inside], axis=1))), n
    # returns: depth along the camera axis, range from the LiDAR, number of points
```
On a synthetic car 11 m away this returned 10.85 m (true 10.85) with `shrink=0.15` and ground removed, and 12.75 m without either, which is why both matter. Notes for real use:
* **Moving objects:** a timing error of 0.1 s at 10 m/s is 1 m, larger than any calibration error. Apply the camera–LiDAR time offset for that run and deskew the revolution.
* **Range:** a car gets about 226 LiDAR points at 10 m, 57 at 20 m and 19 at 30 m. Use it up to about 20–25 m; beyond that accumulate revolutions or report an uncertainty.
* Keep the point count with every result, and stay inside the part of the lens you verified.

---

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `cv2` has no attribute `omnidir` | plain `opencv-python` installed | uninstall it, install `opencv-contrib-python` |
| 0 usable captures | wrong data folder, or the FOV cut the board | open a rectified PNG; widen `--fov`; one `--outdir` per session |
| `only n of 4 board markers found` | markers under about 29 px per side are discarded by the default detector; or the board is at the image edge or hidden | shoot closer; centre the board; `patch_aruco_detect.py` read markers down to about 21 px in tests (about 12 m for our lens). On our real lens-5 data it found no more, so size is not always the reason |
| `planar pose ambiguity` | board small in the image, near-frontal | shoot closer or tilt the board 15–30° |
| `best plane matches the board template 0%` | board outside the LiDAR field, too far, or hidden by people; wrong search window | view the cloud; keep people out; widen `--range-window`; check the cloud has z up |
| ratio camera/LiDAR far from 1, residual grows with distance | lens focal scale | Step 7 |
| solved camera position far from the tape value | a free translation hid a depth error | Step 7 with the camera position fixed |
| overlay on the board fits but a street scene is shifted or rotated | wrong LiDAR frame (axes), or lens error away from the board's bearing | check the axes of the cloud; capture at more bearings |
| LiDAR 2's pcap contains no packets | it sends to UDP port 2369, not 2368 | `--port 2369` |
| video frame is sideways | landscape storage | `--rotate ccw` (or `cw`) |

## Adapting to a different setup

* **Another VLP-16 mount or lens:** change `--cam-pos` and the intrinsics file; repeat Steps 5–9 per lens.
* **A different board:** edit the constants in `calibrate_board.py` (Step 1).
* **Another LiDAR:** the code assumes the VLP-16's rings (`RING_EL` and `ring_index` in `calibrate_board.py`, −15°…+15°). A 32-ring sensor needs those edited; a non-ring sensor (for example a non-repetitive Livox) needs the per-ring template matching reworked. Untested.
* **A tilted LiDAR:** the solver assumes a level sensor and an upright board; level the cloud first.
* **A pinhole camera:** Step 3, then Steps 6–9 (Step 7 still detects a wrong focal length).

## Limits (read before relying on it)

* Verified only for one lens and one LiDAR; near the board's bearing about 0.3–0.5°; the rest of the lens is probably within about 1° but unverified; no numeric far-field check; the lens scale is a single factor.
* Static captures only; timing for moving objects is a separate problem.
* The scripts were tested on synthetic data for crashes and for recovering planted answers, and on our own data; none of that is a guarantee for another rig.

## What is in this repository

* `scripts/`: all code (flat, because the scripts import each other). `calibrate_board.py` (solver), `prep_fastcalib.py` (rectify + convert), `scale_omni.py`, `sweep_focal.py`, `drawing_check.py`, `focal_scale_test.py`, `recentre_check.py` (lens-scale diagnosis), `patch_aruco_detect.py`, `project_capture.py`, `make_stop_capture.py`, `lidar_pair_frame.py`, `pcap_info.py`, `edge_alignment.py` (verification tools).
* `intrinsics/`: the six lens files of our rig and the scaled lens 1 file. `results/`: our extrinsic.
* **[DETAILS.md](DETAILS.md)**: the method in depth, the diagnosis, the evidence, everything that was tried and failed, and the lessons.

No captures, clouds, recordings or photos are included (people appear in them). The vehicle and board drawings the project used are confidential and are not included; keep this repository private unless that has been cleared.

*MUMMAS project, Department of Civil Engineering, IIT Madras: Karthik Mohan with Prof. Nikhil Bugalia and Dr. Geetika. Built on the ideas of `ankitdhall/lidar_camera_calibration` and FAST-Calib.*
