# MUMMAS LiDAR–camera calibration: details and context

Extrinsic calibration between **LiDAR 1 (Velodyne VLP-16)** and **lens 1 of an Insta360 Pro 2** (200° fisheye) on the MUMMAS vehicle-mounted urban sensing rig (IIT Madras, Chennai), plus the diagnosis and verification tools that were needed to make it trustworthy.

> **This is the long record** of the project: results, diagnosis, evidence, everything that was tried and failed, and the lessons. The step-by-step guide for reproducing the method on another setup is in **[README.md](README.md)**.

**Why it exists.** A camera detector gives a box around a car or a bus but no distance. The LiDAR gives distances but does not know what a car is. The calibration says which LiDAR points fall inside a detector's box, so the median range of those points is the object's depth. The first target is a car or a bus between 5 and 20 m in the view of lens 1.

**Status (7 October 2026).** Lens 1 ↔ LiDAR 1 works to about 0.3–0.5° where the calibration board was seen. It has *not* been verified across the whole lens, with a numeric far-field test, or on lenses 2–6. See [What is verified and what is not](#what-is-verified-and-what-is-not).

---

## Contents
1. [Result](#result)
2. [Pipeline at a glance](#pipeline-at-a-glance)
3. [Method, step by step](#method-step-by-step)
4. [Why the first solution was wrong, and the fix](#why-the-first-solution-was-wrong-and-the-fix)
5. [Verification](#verification)
6. [Everything that was tried and did not work](#everything-that-was-tried-and-did-not-work)
7. [Challenges and lessons](#challenges-and-lessons)
8. [Reproduce](#reproduce)
9. [Script reference](#script-reference)
10. [Limitations and next steps](#limitations-and-next-steps)
11. [Data, privacy and confidentiality](#data-privacy-and-confidentiality)
12. [References](#references)

---

## Result

**Convention.** `p_cam = R · p_lidar + t`.
* *Camera frame*: OpenCV (x right, y down, z forward) of the **rectified 106° pinhole image** made from the raw fisheye photo with `intrinsics/lens1_scaled_omni.json` (2880 × 3840, fx = fy = 1085.1, cx = 1440, cy = 1920). The raw photo is stored landscape (3840 × 2880) and is rotated 90° counter-clockwise first.
* *LiDAR frame*: the frame of the capture tool's `.txt` clouds (`x y z intensity ring`). The LiDAR pair test (below) shows this equals the sensor's native VLP-16 frame (x right of the connector axis, y along it, z up), with the sensor mounted so that +y points toward the vehicle's left. That is the "x forward, y left, z up" convention if +x is the vehicle's forward direction. *This frame identification is an inference from the pair test, not an independent measurement.*

```
R = [[ 0.44358, -0.89567, -0.03172],
     [-0.09578, -0.01219, -0.99533],
     [ 0.89110,  0.44454, -0.09120]]
t = [0.541, 0.170, -0.185] m            (|t| = 0.597 m)
euler zyx = [-12.19, -63.01, 101.59] deg
camera axis in the LiDAR frame: azimuth 26.5 deg, elevation -5.2 deg
camera position in the LiDAR frame: (-0.058, 0.569, 0.169) m
bootstrap spread: t SD [5.3, 1.3, 2.7] cm, rotation SD 0.58 deg   (the bootstrap understates the error ~2x)
corner residual: median 12.9 cm, max 18.2 cm   (mostly along the viewing ray; 5-10 px in the image)
```
Full-precision values: `results/extrinsic_lens1_scaled_w08.json`.

**Lens correction that made it work.** The calibrated focal of lens 1 had to be multiplied by **1.304** (fx, fy only; xi, principal point and distortion unchanged), i.e. central focal fx/(1+xi) of 942 px → 1229 px. Lens 5 (one board pose, two captures) asked for 1.168 (1187 px). See [the fix](#why-the-first-solution-was-wrong-and-the-fix).

| Check | Before the lens correction | After |
|---|---|---|
| Camera / LiDAR distance between board positions (1.000 expected) | 0.834 | 1.012 |
| Free-scale factor s | 0.888 | 1.011 |
| Camera position against the vehicle drawing | 1.5 m off | about 0.15 m off |
| Translation spread (bootstrap) | ±13 cm | ±5 cm |
| Rotation spread (bootstrap) | 1.55° | 0.58° |
| Corner residual, median / max | 18.7 / 40.2 cm | 12.9 / 18.2 cm |
| Error along the viewing ray | −37 to +22 cm, growing with distance | −14 to +7 cm, no trend |
| Board bearing in the lens | +40° to +46° | +29° to +36° |

### What is verified and what is not

| Item | Status | Basis |
|---|---|---|
| Lens 1 near the board's bearing (+29° to +36°) | Verified, about 0.3–0.5° | Board outlines in the image (5.0–9.6 px mean on 4 captures at 5–9 m); measured on the data it was fitted to |
| Frame and overall geometry | Verified by eye | 21 July street overlay; LiDAR pair test |
| Camera position | Independent check passed | Within 8 cm sideways and 13 cm vertically of the vehicle drawing; the drawing never entered the solve |
| Centre and right of lens 1 | Probably within about 1° | Visual only |
| Left of lens 1 | **Not verified**; up to a couple of degrees possible | The lens scale was validated only near +31° |
| Numeric far-field check | **Open** | The scene-edge test was inconclusive in two scenes |
| Lenses 2–6 | **Not calibrated** | Lens 5: one board pose only |
| Timing for each run | Tool exists (separate project) | Must be applied to every clip: 0.1 s at 10 m/s is 1 m |

The lens scale was tuned with the LiDAR range as the ruler, so the distance-ratio improvement is partly circular. The camera position against the drawing and the 21 July street are the independent parts.

---

## Pipeline at a glance

```
raw captures (cam_s*.jpg fisheye + lidar_s*.npz)           intrinsics/lensN_calibration_omni.json
        |                                                              |
        |                                              [diagnosis, only if the distances disagree]
        |                                              sweep_focal -> drawing_check -> recentre_check
        |                                              -> focal_scale_test  =>  scale factor
        |                                                              |
        |                                                  scale_omni.py  => lens1_scaled_omni.json
        v                                                              v
 prep_fastcalib.py  --omni lens1_scaled_omni.json --fov 106   (rectified PNG + x y z intensity ring TXT)
        |
        v
 calibrate_board.py   camera: ArUco -> PnP (IPPE) -> board pose
                      LiDAR : plane + template with holes -> board corners
                      solve : pooled Kabsch (SVD), outlier rejection, bootstrap, extrinsic-free checks
        |
        v
 extrinsic_*.json  ->  project_capture.py (pictures)  ->  July street: pcap_info, make_stop_capture,
                                                           lidar_pair_frame, edge_alignment
```

---

## Method, step by step

### 1. Hardware and geometry facts used
* **Camera:** Insta360 Pro 2, six fisheye lenses, 200° each, native 3840 × 2880 per lens (the lens calibration frame is portrait, 2880 × 3840).
* **LiDAR:** VLP-16, 16 rings 2° apart from −15° to +15°, 10 Hz, 99.5 ms per revolution, 754 packets/s, mounted about 2.0 m above the ground. LiDAR 1: IP 192.168.11.201, UDP port 2368. LiDAR 2: IP 192.168.12.201, UDP port 2369 (excluded from this work).
* **Ring spacing** ≈ 0.035 × range. A 240 mm hole is crossed by 3.4 rings at 2 m, 2.3 at 3 m, 1.7 at 4 m and 1.4 at 5 m, so holes resolve only within about 2.3 m, while the board *plane* is detectable much farther.
* **Camera placement** from the vehicle drawing (used for diagnosis and verification, not in the final solve): the camera sits on the vehicle centre line; LiDAR 1 is about 0.49 m to one side, about 0.06 m ahead of the camera's line and about 0.04 m below the camera's lens mark. In the LiDAR frame the camera is at about (−0.060, +0.494, +0.038) m, good to about 5 cm (about 0.3° at 10–15 m).

### 2. Calibration board
1400 × 1000 mm plate, four Ø240 mm holes at (±250, ±200) mm, four ArUco markers (6×6 dictionary) centred at (±550, ±350) mm on the drawing. The board preparation document's final model says (±545, ±345) mm (it assumes a 210 mm marker with white border); the difference is under 1% of the marker spacing. Marker ids per that document: 42 top-left, 81 top-right, 68 bottom-left, 55 bottom-right. The solver labels markers by their position in the image, so the ids do not matter.

### 3. Capture data (not in this repo)
Per capture: `cam_s<ts>.jpg` (fisheye photo) and `lidar_s<ts>.npz` (keys `xyz_m`, `intensity`, `ring`, `distance_m`). The September 2026 campaign: session `20260922_120303` (LiDAR 1 + lens 1, 39 captures) and `20260922_122743` (lenses 2, 3, 5, 6, 178 captures). The board was hand-held by two people. Planned distance 2–3.5 m; in practice about 5–10 m from the LiDAR.

### 4. Lens model and rectification — `prep_fastcalib.py`
Each lens has an omnidirectional (Mei) model: `K`, `xi`, `D`, calibrated on a 16×6 chessboard with 50 mm squares at 2880 × 3840 (RMS 0.71–1.08 px). Lens 1: fx 1940.9, fy 1930.7, cx 1523.6, cy 2036.2, xi 1.0545, D = [0, 0, −0.0333, −0.0298]; the calibration flags (14) fixed the skew and the radial terms k1, k2 at zero. Each photo is rotated 90° counter-clockwise to the calibration orientation, then rectified (`cv2.omnidir.initUndistortRectifyMap`, perspective rectification, R = identity) to a pinhole image with fx = fy = (W/2)/tan(FOV/2), principal point at the image centre. The rectified frame has the same camera axes as the fisheye, so the extrinsic is valid for both. The field of view matters: 88° cut off the right half of the board; 120° worked for detection; 106° is used with the corrected lens so the markers keep their pixel size.

### 5. Camera side — `calibrate_board.py`
ArUco detection of the four marker centres (diagonal intersection of each detected quad), `solvePnPGeneric` with `SOLVEPNP_IPPE` on the four centres (1.1 × 0.7 m apart, so the pose is much better constrained than from one marker). IPPE returns two candidate poses for a planar target; a capture is rejected only if they differ by more than 3 cm at the board corners. Output: board pose, the four plate corners in the camera frame, camera-to-board distance. Marker detection also needs small distant markers: OpenCV discards candidates under about 3% of the image's longer side (about 29 px per marker side) before decoding. `patch_aruco_detect.py` adds a relaxed second attempt (lower size gate, wider threshold windows, 2× upscale). It cannot help once a marker has fewer than about 3 pixels per module in the raw image (about 24 px per side; roughly 10–12 m for our lens, whose corrected central focal length is about 1229 px). In a rendered test (with the *uncorrected* lens, blur and noise) the default detector found 4 of 4 markers at 38 px, 2 of 4 at 31 px and none at 27 px or less; the relaxed one found all four down to 21 px. On our real lens-5 captures it found no more, so size was not the only reason.

### 6. LiDAR side — `calibrate_board.py`
1. Keep points within ±`--range-window` metres (default 2.2; 0.8 for the final run) of the camera-measured board distance.
2. Candidate vertical planes are the best straight lines in the top-down view (scan every angle, count points within ±5 cm). Plain 3-point RANSAC was rejected: when the three points fall on a narrow strip (a person, a pole) the plane swings about it.
3. Tukey-weighted plane refit to every point near the plane.
4. Per-ring occupancy: for each ring, which stretches of the plane have returns and which are hidden behind something in front.
5. Template match of a 1.4 × 1.0 m plate **with four 240 mm holes**. Cost per ring = `min((miss/σ)², cap) + min((viol/σ)², cap) + unexplained/0.07`, where *miss* is metres of predicted board with no data, *viol* is metres of data where a hole is predicted, and *unexplained* is data on the plane the template does not account for (σ = 3 cm). The holes pin the vertical position, the weakest axis (13.8 cm uncertainty without them).
6. Refit the plane using only points inside the plate's solid material, fit again, and read off the four plate corners.
7. A capture passes if the template match is at least 75% over at least 3 rings.

Three bugs found on a simulator and fixed: a template placed away from the data scored a perfect zero; "something in front" excused missing data, so a 1.4 m template matched a 0.25 m strip at 99%; the unexplained-data penalty saturated.

### 7. Solve — `calibrate_board.py`
Pooled **Kabsch (SVD)** over the corners of all passing captures (LiDAR corners ↔ camera corners), weights `1/(0.02² + (1.25·sd_v)²)`, outlier captures rejected (threshold max(6 cm, 3 × median residual)), bootstrap over captures for the spread. This re-implements the corners-to-corners solve of `ankitdhall/lidar_camera_calibration` without ROS or a GUI and with both corner sets found automatically. Extrinsic-free checks (a rigid transform preserves distances between board positions and angles between board normals) localise which sensor is wrong: the median camera/LiDAR distance ratio (scale), the board-normal angle difference (orientation), a free-scale fit (Umeyama), and the residual of each capture in the camera frame against its distance and bearing.

---

## Why the first solution was wrong, and the fix

**Symptom.** 17 of 39 captures passed, but the pooled extrinsic did not agree with itself: corner residual median 18.7 cm (max 40.2), bootstrap translation ±13 cm, camera/LiDAR distance ratio 0.834 instead of 1.000, residual mostly along the viewing ray (−37 cm at 4.1 m, 0 at 5.9 m, +22 cm at 6.6 m). Within one board position the residuals agreed; between positions they differed, so it was not random noise.

**Diagnosis, in the order it happened.**
1. *Marker layout*: compared with the drawing and the board document. Ruled out (under 1%).
2. *LiDAR range scale*: the board's chords measured 1.41 m against the true 1.40 m. Ruled out.
3. *A free translation hides a depth error.* The solved camera position, (+1.43, +0.76, +0.12) m, was 1.5 m from the vehicle drawing's (−0.06, +0.49, +0.04) m: the solver had slid the camera along the viewing direction to cancel a depth mismatch. `drawing_check.py` fixes the camera to the drawing's position and compares the camera's PnP distance with the LiDAR range seen from there: **0.805 on all 17 captures (0.79–0.82), over 5–8.3 m**, with a straight-line fit `camera = 0.818 × LiDAR − 0.10 m`. That is a scale error, not an offset. (Lens 5, one pose: 0.864; this depends on which side of LiDAR 1 the camera is, 0.864 or 1.035, and the drawing puts it on the first side.)
4. *Angle-dependent lens error?* `recentre_check.py` re-rectifies each raw photo with a virtual camera aimed at the board and compares the PnP distance: ratio **1.000** (0.995–1.004, 16 captures). So the model is consistent between the lens centre and 40° off-axis. A simulation showed that a uniform focal error also gives 1.000, so this test is blind to it. It rules out only an angle-dependent error.
5. *Uniform focal error.* The six lens calibrations disagree: central focal fx/(1+xi) is 942, 966, 1200, 1029, 1016 and 920 px for lenses 1–6, a 1.30× spread for identical hardware, so at most one can be right (lens 3 also has fx and fy 4% apart). `focal_scale_test.py` scales a lens's fx, fy by λ, re-rectifies from the raw photo (the rectified image is zoomed by the same factor so the markers stay detectable) and finds λ where camera distance equals LiDAR range: **lens 1: λ = 1.304 (1229 px), all 17 captures within 0.984–1.022; lens 5: λ = 1.168 (1187 px)**. Lens 3's calibration (1200 px) and an earlier thesis calibration (1225 px) land in the same place.

**The fix.** `scale_omni.py` writes `lens1_scaled_omni.json` (fx, fy × 1.304; everything else unchanged). `prep_fastcalib.py --fov 106` rectifies with it (fx = fy = 1085.1, so the markers keep their pixel size), and `calibrate_board.py` re-solves with a 0.8 m search window. A narrower window removed most wrong-object matches; the solution did not change (21 of 39 captures usable, 19 used, 2 rejected).

**Caution.** λ scales the whole projection curve by one factor and was validated only near +31° from the lens axis. Treat the left half of the lens as unverified.

---

## Verification

* **Board outlines** (`project_capture.py`): the camera's plate outline (green) and the LiDAR plate moved through the extrinsic (red) are 5.0–9.6 px apart on average (maxima 8–15 px) on four captures at 5.1, 6.7, 8.4 and 9.4 m: 0.3–0.5°. A 1° rotation error is about 19 px at fx = 1085.1, whatever the range.
* **21 July street, a scene the calibration never saw** (`make_stop_capture.py`): about 10 revolutions (248,900 points) of LiDAR 1 from a stationary stretch of clip `clip_20260721_072016_1784598666`, projected on a frame of `lens1.mp4` (3840 × 2880, rotated 90° counter-clockwise; video time 5.5 s; LiDAR window 2.0–3.0 s; the vehicle was standing still so timing does not matter). The rings land coherently on the shopfronts, the road and the far end of the street. Judged by eye only.
* **Which frame are the LiDAR clouds in?** The `.pcap` decoder's convention was unknown. Eight candidate mappings (4 rotations, with and without a mirror) all looked plausible when projected on the image, because the rings cross the same pixels whatever the mapping. Mirrored frames are impossible (the solve uses a proper rotation and ordered board corners, which needs a right-handed frame). `lidar_pair_frame.py` moves LiDAR 2's cloud by the January LiDAR 2 → LiDAR 1 extrinsic (translation (−0.1239, 0.9365, −0.0125) m, about 1.3° yaw, five repeats) and measures how much of it lands within 0.25 m of LiDAR 1's cloud (building faces and poles, 5–30 m, above the ground): **50.7% for yaw 90 and 50.6% for yaw 270, against 9.7% (yaw 0) and 9.1% (yaw 180)**. A mapping and its 180° partner score the same. Yaw 90 (the plain Velodyne output) was chosen: the solved camera position lies on the +y side as that mapping gives, and the picture is coherent. The direction of the January transform is not certain, so this is a strong inference, not a proof.
* **Scene-edge alignment** (`edge_alignment.py`): finds depth jumps in each LiDAR ring (silhouettes), projects them and slides the projection sideways to see where it best sits on image edges. **Inconclusive** in the foliage scene (contrast 1.07–1.25) and in the street (contrast 1.09; the bands disagreed, −34 and +44 px; two thirds of the edge points were on a hoarding with periodic panels, which makes the score peak at several shifts). It is not evidence for or against the extrinsic. It measures only the horizontal shift.
* **Which pcap is which LiDAR:** `pcap_info.py` reads the source IP and port. `lidar_1_clip.pcap`: 192.168.11.201, port 2368, 37,676 packets over 50.0 s. `lidar_2_clip.pcap`: 192.168.12.201, port 2369, 37,675 packets.

---

## Everything that was tried and did not work

| What | Result | Why it was not used |
|---|---|---|
| Hand-built board solve (RANSAC planes, gap detection, hand-marked holes) | 11.9 px RMSE on 32 correspondences; translation SD up to 12.6 cm | Weakly constrained; right only at 2–4 m. The board stayed in one pose for a whole session (centre moved 3–13 cm, tilt 0.6–10.4°). Six unknowns need varied geometry: in simulation 1.0 cm / 0.18° with varied poses against 7.3 cm / 0.51° with one pose |
| AprilTag on the raw fisheye and rectified views | 0 tags across tag36h11, tag25h9, tag16h5, tagStandard41h12, tagCustom48h12 | Not detectable; holes marked by hand instead (about 2 min per capture) |
| Hough circles for the holes | 3,173 false detections on foliage; every real hole missed | Holes are see-through with weak edges |
| FAST-Calib (Python port) + Koide `direct_visual_lidar_calibration` refinement | Koide 176 mm board RMSE against 6.7 mm for FAST-Calib; about 3° apart; the unrefined seed beat the refined one at range | Unresolved; one stop processed, a second stationary window unprocessed. A good self-fit is not evidence |
| FAST-Calib on the September data | 0 detections | Rectification at 88° cut off the right half of the board; the hole detector then starved at distance (9–13 edge points where four circles need about 16) |
| Inherited thesis transform (B.Tech CE4060, 2026) | Wrong camera model; translation 2.09 m against about 0.9 m expected; different intrinsics | Rejected. Its camera-to-IMU transform and time shift (−0.2323 s) remain useful |
| `ankitdhall/lidar_camera_calibration` in a ROS Noetic Docker container | Built after porting its old ArUco code to OpenCV 4; needs live ROS topics, manual edge marking and an X server | Re-implemented its corners-to-corners SVD in Python (`calibrate_board.py`) |
| `livox_camera_calib`, deep-learning methods (RegNet, CalibNet, LCCNet) | Studied, not run | Need dense Livox scans or 64-beam training data; domain gap to a 16-beam fisheye rig |
| Plane-based LiDAR board detection (plain RANSAC) | Picked thin strips (people, poles) | Replaced by line search in the top view + template with holes |
| Free-scale (Umeyama) check as a scale test | s = 0.888, residual barely dropped | It scales the board's own (metric) shape too, so it cannot detect a camera-only depth scale; misleading |
| Rectified-focal sweep with a free translation (`sweep_focal.py`) | Shallow minimum at k = 1.11 | The free translation hid the depth error; only informative as a first look |
| Re-rectifying aimed at the board (`recentre_check.py`) | Ratio 1.000 | Blind to a uniform focal error (see simulation); rules out only an angle-dependent error |
| Mutual information, "near returns on the bonnet" and an edge score to pick the LiDAR frame | Inconclusive | Replaced by the LiDAR pair test |
| Scene-edge alignment as a numeric far-field check | Inconclusive in two scenes | Foliage and periodic hoardings |
| Camera lag by optical flow (timing project) | +3.76, −8.00, +0.64, −6.94 s on four clips | Not usable |

---

## Challenges and lessons

| Challenge | Cause | What fixed it |
|---|---|---|
| `cv2` has no attribute `omnidir` | Plain `opencv-python` installed | Uninstall it, install `opencv-contrib-python` |
| "0 succeeded, 0 skipped" | A wrapper swallowed the child's log; wrong output folder | Run `main.py` directly; one output folder per session |
| Half the board missing | 88° rectification | 120° (then 106° with the corrected lens) |
| A whole analysis withdrawn | July and September captures in one folder (15 + 39 PNGs) | One `--outdir` per session |
| A "not usable" verdict withdrawn | A distance column took the median of all points in a crop | Column dropped; look at the data first |
| The captures disagreed by 18.7 cm | Lens focal scale (see above), hidden by a free translation | `drawing_check.py` + `focal_scale_test.py` + `scale_omni.py` |
| Markers not found at long range | ArUco size gate (about 29 px per side, about 8.5 m for our lens) | `patch_aruco_detect.py` (read markers down to about 21 px in tests); beyond about 10–12 m shoot closer |
| Which pcap is which LiDAR | File names and metadata cannot be trusted | `pcap_info.py` (source IP and port) |
| LiDAR 2's pcap found nothing | It sends to UDP port 2369, not 2368 | `--port 2369` |
| Video rotation | Lens video stored landscape; OpenCV can silently apply a stored rotation flag | Explicit `--rotate ccw`; the flag is switched off |
| Unknown decoder frame | Eight possible mappings | LiDAR pair test |

**Lessons.** A good self-fit is not evidence: test on something the fit never saw. Free parameters can hide errors: fix what you can measure (here, the translation from the vehicle drawing). Look at the data before concluding. Keep each session in its own folder. Fail loudly. Check what is what (which file, which frame, which rotation). Several early diagnoses in this project were wrong and were withdrawn when a test showed it.

---

## Reproduce

**Environment** (Windows, PowerShell, Python 3.11):
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-contrib-python
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import cv2; print(hasattr(cv2,'omnidir'), hasattr(cv2,'aruco'))"   # must print True True
```
PowerShell blocks `Activate.ps1`; call the venv interpreter directly. The line-continuation character is a backtick; one command per line is safest. All scripts import each other by name, so **run everything from the `scripts` folder**.

**Lens 1, from raw captures to an extrinsic** (replace `<lens 1 raw folder>`):
```powershell
cd scripts
python scale_omni.py --omni ..\intrinsics\lens1_calibration_omni.json --lam 1.304 --out ..\intrinsics\lens1_scaled_omni.json
python prep_fastcalib.py --fastcalib . --src "<lens 1 raw folder>" --omni ..\intrinsics\lens1_scaled_omni.json --fov 106 --outdir data_sep22_scaled
python calibrate_board.py --data data_sep22_scaled --fx 1085.1 --fy 1085.1 --cx 1440 --cy 1920 --range-window 0.8 --debug-dir cal_debug --out ..\results\extrinsic_lens1_scaled_w08.json
python project_capture.py --data data_sep22_scaled --extrinsic ..\results\extrinsic_lens1_scaled_w08.json --fx 1085.1 --fy 1085.1 --cx 1440 --cy 1920 --out-dir proj_check
```

**A new lens** (the method that found the lens 1 scale): run `calibrate_board.py` once with the default 831.4 px pinhole to get detections → `sweep_focal.py --data <folder> --cache sweep_cache_lensN.pkl` (writes the cache) → `drawing_check.py --cache sweep_cache_lensN.pkl` (range table, needs the right camera position) → `focal_scale_test.py --src <raw folder> --omni <lensN json> --cache sweep_cache_lensN.pkl` (gives λ) → `scale_omni.py` → `prep_fastcalib.py` with `--fov` such that fx_new = 831.4 × λ (`fov = 2·atan(1440/(831.4·λ))`) → `calibrate_board.py` with the matching `--fx --fy`.

**The 21 July street test:**
```powershell
python pcap_info.py "<clip>\lidar_1_clip.pcap" "<clip>\lidar_2_clip.pcap"
python lidar_pair_frame.py --pcap1 "<clip>\lidar_1_clip.pcap" --pcap2 "<clip>\lidar_2_clip.pcap"
python make_stop_capture.py --pcap "<clip>\lidar_1_clip.pcap" --video "<clip>\lens1.mp4" --video-time 5.5 --rotate ccw --omni ..\intrinsics\lens1_scaled_omni.json --yaw-deg 90
python project_capture.py --data data_stop --extrinsic ..\results\extrinsic_lens1_scaled_w08.json --fx 1085.1 --fy 1085.1 --cx 1440 --cy 1920 --ids sSTOP --no-board-check --out-dir proj_stop
```

**Using the extrinsic for object depth.** Run the detector on the *same* rectified images (106°, `lens1_scaled_omni.json`, rotated counter-clockwise). Project the LiDAR with `p_cam = R p + t`, `u = fx·x/z + cx`, `v = fy·y/z + cy`. Shrink the box about 15% per side, drop ground returns, take the median (or a low percentile for the nearest face), keep the point count. Apply the per-run camera–LiDAR timing offset for moving objects. Up to about 20–25 m one revolution is enough; beyond that accumulate revolutions or report an uncertainty. A car gives about 226 points at 10 m, 57 at 20 m and 19 at 30 m. This has **not yet been tested on a real car** against a tape measure.

---

## Script reference

All in `scripts/`. "Tested" means tested on synthetic data for crashes and for recovering a planted answer; none of those tests is a conclusion about real data.

| Script | Purpose | Notes |
|---|---|---|
| `calibrate_board.py` | Board-based extrinsic: ArUco PnP + LiDAR template + pooled Kabsch + checks | The working copy that produced the results, with the ArUco patch applied |
| `prep_fastcalib.py` | Rectify fisheye photos to a pinhole image; convert `.npz` clouds to `.txt` | Changed from the original: no FAST-Calib sample is needed (falls back to 5 columns) |
| `scale_omni.py` | Write a lens file with fx, fy scaled | |
| `patch_aruco_detect.py` | Patch `calibrate_board.py` to detect small, distant markers (backup `.bak` written; idempotent) | Already applied to the working copy of `calibrate_board.py` |
| `sweep_focal.py` | Cache the detections; re-solve for a grid of rectified focals | Tested |
| `drawing_check.py` | Range table with the drawing's camera offset; rotation-only focal sweep; shows the camera-side dependence | Tested |
| `recentre_check.py` | Re-rectify aimed at the board and compare distances | Tested |
| `focal_scale_test.py` | Find the lens focal scale λ at which camera distance equals LiDAR range | Tested: recovered a planted 1.24 as 1.242 |
| `project_capture.py` | Project a capture's cloud on the rectified image; board outlines | Tested |
| `edge_alignment.py` | Scene-edge alignment (horizontal shift only), bands, overlay | Tested; inconclusive on real scenes |
| `make_stop_capture.py` | Build a capture from a stationary pcap stretch + a video frame; own VLP-16 decoder; frame candidates | Decoder tested to 1 mm against an analytic scene (self-consistency; not against a sensor spec) |
| `lidar_pair_frame.py` | Find the frame mapping from the two LiDARs and the January extrinsic | Tested |
| `pcap_info.py` | Source IP, port, rate of a pcap | |

---

## Limitations and next steps

* **Left half of lens 1 is unverified.** A dedicated capture would fix this: the board on a stand, 2–2.5 m from the LiDAR measured with a tape, at five positions across the lens (centre, a quarter from each side, near each edge), three captures per position. At this range the markers are 70–100 px and the LiDAR resolves the holes. The same session gives each other lens's scale with ground truth.
* **A hold-out test** on the existing board data (solve without one board position, measure the error on it) would give an honest out-of-sample number. It cannot test other bearings.
* **Tape-measure test on a real car** at 10, 15 and 20 m, vehicle stationary, to test the whole chain on the target.
* **Lenses 2–6** are not calibrated. Lens 5 was detected on only 2 of 30 captures (one board pose); why is not settled (the markers are probably too small at the board's distance, but a failing image has not been looked at).
* **Timing** per run (separate project, `mummas-timing`) must be applied to moving objects.
* **Decoder frame** is an inference (see Verification); confirm with the capture tool's decoder.
* Not done: a numeric far-field check; a second Koide stationary window; fusion across all six lenses.

---

## Data, privacy and confidentiality

* **No captures, clouds, pcaps, videos or photos are in this repo** (see `.gitignore`). The September captures show two people holding the board and the July frames show the public street; a privacy blur pass (faces, number plates) is needed before any image is published.
* The vehicle and calibration-board **drawings are SimTest Dynamics documents marked company confidential** and are not included. The code contains the board dimensions it needs, and this document quotes the few vehicle offsets derived from the vehicle drawing. Keep the repository **private**, or get permission before making it public.
* The lens calibration files (`intrinsics/`) and the extrinsic result (`results/`) are small and are included.

---

## References

* `ankitdhall/lidar_camera_calibration` (corners-to-corners SVD between camera and LiDAR board corners) — re-implemented here without ROS.
* `kausikp11/FAST-Calib_wo_ros_mech_solid_python_version` (Python port of FAST-Calib for mechanical LiDARs) — used for the first attempts and as the prep format reference.
* `koide3/direct_visual_lidar_calibration` (targetless LiDAR–camera calibration) — tried, disagreed with the board result.
* `velo2cam_calibration` — same kind of target; its paper reports the same failure to find circles at range with a VLP-16.
* `hku-mars/livox_camera_calib`, `Deephome/Awesome-LiDAR-Camera-Calibration` — surveyed.
* Mei & Rives, a unified omnidirectional camera model (OpenCV `cv2.omnidir`); OpenCV ArUco and `solvePnPGeneric` (IPPE).
* Manish et al., *Remote Sensing* 14(1) 231, 2022 — stockpile volume with mobile VLP-16 (the downstream use, separate pipeline).

*Authors: Karthik Mohan (Department of Civil Engineering, IIT Madras) with Prof. Nikhil Bugalia and Dr. Geetika.*
