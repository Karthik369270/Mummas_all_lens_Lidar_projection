# LiDAR 1 to lens 1-6 extrinsics (Insta360 Pro 2, VLP-16), collected 3 Nov 2026

Convention everywhere: `p_cam = R @ p_lidar + t`. LiDAR: x forward, y left, z up. Camera: OpenCV (x right, y down, z forward), portrait 2880 x 3840 (stored frames rotated 90 deg counter-clockwise).

## Files per lens folder

| file | use |
|---|---|
| `extrinsic_L1_lensN_rectified.json` | for the rectified pinhole image made with `lensN_scaled_*_omni.json` and `rectified_pinhole_*.yaml` (fx = fy, cx 1440, cy 1920) |
| `extrinsic_L1_lensN_fisheye.json` | for the raw fisheye frame; contains a `lens` block (scaled file + edge term `c (1 + a theta^2)`), use with `scripts\project_video_radial.py`. Its `lens.omni` path is relative to `Calib_Check\` (`work\intrinsics\...`); the same file is copied here |
| `lensN_scaled_lamX_omni.json` | the lens file used: original calibration with fx, fy multiplied by lambda (xi, centre, distortion unchanged) |

Lens 1 has only the rectified extrinsic (pinhole fx = fy = 1085.1, fov 106 deg, from the repo `results\extrinsic_lens1_scaled_w08.json`).

## Summary

| lens | board session | lambda | captures kept | marker error (rectified) | rotation SD (bootstrap) | edge term a (fisheye file) | axis azimuth / elevation | camera position in LiDAR 1 frame |
|---|---|---|---|---|---|---|---|---|
| 1 | 22 Sep 2026 | 1.304 | 19 / 21 | corner residual 12.9 cm | 0.58 deg | none | +26.5 / -5.2 | (-0.058, 0.569, 0.169) solved |
| 2 | 22 Sep 2026 | 1.224 | 41 / 52 | 0.99 deg | 0.29 deg | -0.097 fitted | +90.3 / -2.7 | (0.035, 0.461, 0.225) photos, fixed |
| 3 | 22 Sep 2026 | 0.966 | 21 / 22 | 0.52 deg | 0.22 deg | -0.097 borrowed from lens 2, c 0.955 | +153.3 / +4.6 | same, fixed |
| 4 | **3 Nov 2026** | 1.256 | 34 / 34 | 0.21 deg | 0.26 deg | -0.075 borrowed from lens 6, c 1.007 | -160.6 / -2.3 | same, fixed |
| 5 | 22 Sep 2026 | 1.162 | 8 / 8 | 0.25 deg | 0.41 deg | -0.067 fitted | -85.6 / -2.7 | same, fixed |
| 6 | 22 Sep 2026 | 1.244 | 18 / 20 | 1.30 deg | 0.30 deg | -0.075 fitted | -26.3 / -9.1 | same, fixed |

The bootstrap SD covers only the spread between captures, not the lens-model or camera-position errors (those are larger; see below).

## Lens 4 (new, 3 Nov 2026 session `session_20261103_164005`, 65 captures)

- The board was 5.4 to 9.9 m from the LiDAR, behind the vehicle. Markers are 12 to 34 px wide; the relaxed detector in `calibrate_board_v2.py` finds them.
- On the full cloud the LiDAR search locked onto another flat object at azimuth +38 deg in 20 captures. The clouds were cut to |azimuth| > 110 deg (`work\data_lens4_*_rear`, derived data only; raw files and code unchanged). After that, 40 captures matched the board.
- Scale: camera / LiDAR distance ratio 0.797 with the original file. **lambda = 1.256** (camera position from the photos). The free-focal solve gives 0.987 x this focal, so the effective lambda is about 1.24. The ratio depends on bearing: 0.79 on one side, 0.85 to 0.88 on the other.
- Solve (`solve_markers_pnp.py`, rotation only, camera at the photo position): 34 captures, none rejected, marker error 0.21 deg median (0.42 max). With the position left free it lands at (0.125, 0.516, 0.193), 10 cm from the photo position. `calibrate_board_v2.py` corner residuals are 5 to 12 cm. The board outlines and the far cars and people line up in `work\proj_L1_lens4_photopos\`.
- The board stays 13 to 22 deg off the lens axis and on one side of it. The edge term is therefore not measurable and was borrowed from lens 6.
- Off-axis check against the LiDAR 1 puck, which is visible in lens 4: the puck is seen about 15 deg (horizontal) and 8 deg (vertical) away from where the model puts it, at 50 to 67 deg off axis on the side the boards never reached. Lens 4's file is unreliable there (principal point 250 px off centre, tangential p2 = -0.099).
- Street check (clip M03, lag 0.5 s, `work\edgealign\val_lens4_board_th*.txt`): with points within 40 deg the yaw residual is +2.1 deg; within 25 deg the peak is broad (-2.2 to +3.2 deg). The method read +-0.8 deg on lenses 5 and 6. The rotation is 2.2 deg from the earlier street-only estimate.
- **Use lens 4 within about 25 deg of its axis**, on the side where the boards were (and near the axis). Further out, expect several degrees of error.

## What is and is not verified (all lenses)

- Verified: rotation at the board positions; the scale at the centre (camera / LiDAR distance); street overlays in the central part of each lens (clip M03).
- Not verified: the camera position per lens (one photo-based position is shared by lenses 2 to 6; the real optical centres differ by several cm per lens); pitch at 10 to 20 m; lens edges beyond about 45 deg (lenses 2, 6), 25 deg (lens 4), or no edge data at all (lenses 3, 5).
- The scaled lens files are right near the centre and wrong at the edge (CLAUDE.md, intrinsics caution).

## Lens 1 street check (4 Nov 2026)

Edge alignment on clip M03 (`work\edgealign\val_lens1_th*.txt`, 41 frames, lag 0.5 s, scaled lens file, no edge term): yaw residual +0.1 deg using points within 25 deg and within 40 deg of the axis (contrast 1.63 and 1.39), +0.3 deg within 60 deg (contrast 1.28). One sharp peak each time, the cleanest of all lenses (lenses 5 and 6 read +-0.8 deg, lens 4 +2.1 deg). This checks yaw only, not pitch.

## Stitched 360 image and yaw-fixed files (4 Nov 2026)

- `stitched_equirect\`: `stitch_lidar_equirect.py` (stitches raw lens frames with these files; equirectangular, centre = LiDAR forward) and its LiDAR 1 extrinsic:
  `extrinsic_L1_stitched_equirect.json` (v1, original per-lens extrinsics) and `_v2_yawfix.json` (made with `--yaw-fix=0,-2.3,-1.5,1.7,0.9,-1.0`).
  Same R, t; each is valid only for panoramas made with its own settings. Not valid for Insta360's stitched video.
- `lensN\extrinsic_L1_lensN_fisheye_yawfix.json` (lenses 2-6): rotation turned about the LiDAR vertical by the median street-edge offset of M03, M34, M35 and
  run_20260526_085347_7039. Good for lenses 5, 6; moderate for lens 4; uncertain for lenses 2, 3. Details: `work\stitch_20260526\out_v2\README.md`.
- LiDAR 1 cannot see 74-108 deg to its left (camera mast, LiDAR 2) nor low rings 108-230 deg (rear frame): no depth there from LiDAR 1.
