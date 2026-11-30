#!/usr/bin/env python3
"""
focal_scale_test.py

Finds, for one lens, the factor lambda by which that lens's calibrated focal
length (fx, fy in its *_calibration_omni.json) would have to be multiplied for
the camera's distance to the board to match the LiDAR's range. xi, the principal
point and D are left as calibrated.

Why this and not the earlier k sweeps
    sweep_focal.py and drawing_check.py scaled the focal length of the rectified
    pinhole image used in PnP. That is not the quantity the calibration gets
    wrong. If the lens calibration's focal is wrong, the whole rectification is
    wrong, so this script changes the focal in the lens model itself, redoes the
    rectification from the RAW fisheye image, and measures the board distance.
    The rectified image is zoomed by the same factor, so the markers keep the
    same pixel size and stay detectable.

What it needs
    --src      the raw folder with cam_s*.jpg for that lens
    --omni     that lens's *_calibration_omni.json
    --cache    sweep_cache*.pkl for that lens (ids and LiDAR corners from sweep_focal.py)
    --cam-pos  the camera position in the LiDAR 1 frame (default is the drawing's)

Output
    per lambda: how many captures were detected, and the median of
    (camera PnP distance) / (LiDAR range seen from the camera).
    lambda* is where that ratio crosses 1.00, and the central focal length it
    implies is lambda* x fx / (1 + xi).

How to read it
    The six lens calibrations disagree: central focal lengths 920 to 1200 px, for
    six copies of the same lens. If lens 1 and lens 5 both come out near the same
    central focal (about 1200 to 1275 px, the value lens 3 and the thesis calibration
    already give), the calibrated focal lengths are the problem and the lens model
    needs refitting. If they come out very different from each other, something
    else is going on.

Usage (from the FAST-Calib folder; needs calibrate_board.py, prep_fastcalib.py, recentre_check.py)
    python focal_scale_test.py --src "<lens 1 raw folder>" --omni "...\\lens1_calibration_omni.json" --cache sweep_cache.pkl
    python focal_scale_test.py --src "<lens 5 raw folder>" --omni "...\\lens5_calibration_omni.json" --cache sweep_cache_lens5.pkl

Nothing here has been run on your data.
"""

from __future__ import annotations

import argparse
import math
import pickle
import re
from pathlib import Path

import cv2
import numpy as np

import calibrate_board as cb
import prep_fastcalib as prep
import recentre_check as rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--omni", required=True, type=Path)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--cam-pos", default="-0.060,0.494,0.038")
    ap.add_argument("--fov", type=float, default=120.0)
    ap.add_argument("--ids", default="42,55,68,81")
    ap.add_argument("--lmin", type=float, default=0.90)
    ap.add_argument("--lmax", type=float, default=1.60)
    ap.add_argument("--lstep", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N cached captures")
    a = ap.parse_args()

    ids = tuple(int(x) for x in a.ids.split(","))
    K, D, xi, wh = prep.load_omni(a.omni)
    W, H = wh
    fx0 = (W / 2) / np.tan(np.radians(a.fov) / 2)
    c = np.array([float(x) for x in a.cam_pos.split(",")])
    items = pickle.loads(Path(a.cache).read_bytes())
    if a.limit:
        items = items[:a.limit]
    files = {}
    for p in a.src.iterdir():
        m = re.match(r"cam_(s\d+)\.(jpg|jpeg|png)$", p.name, re.I)
        if m:
            files[m.group(1)] = p
    items = [it for it in items if it["id"] in files]
    obj_m = cb._xyz0(cb.MARKER_XY)
    lams = np.arange(a.lmin, a.lmax + a.lstep / 2, a.lstep)
    c_central = 0.5 * (K[0, 0] + K[1, 1]) / (1 + xi[0, 0])
    print(f"{len(items)} captures; lens calibration: fx {K[0,0]:.0f}, fy {K[1,1]:.0f}, xi {xi[0,0]:.3f}, "
          f"central focal {c_central:.0f} px; camera at ({c[0]:+.3f}, {c[1]:+.3f}, {c[2]:+.3f}) m\n")

    ratios = np.full((len(items), len(lams)), np.nan)
    for i, it in enumerate(items):
        raw = cv2.imread(str(files[it["id"]]), cv2.IMREAD_COLOR)
        if raw is None:
            continue
        raw, note = prep.orient(raw, (W, H))
        if raw is None:
            print(f"  {it['id']}: orientation failed ({note})")
            continue
        r_pred = float(np.linalg.norm(it["A"].mean(0) - c))
        for j, lam in enumerate(lams):
            Kl = K.copy()
            Kl[0, 0] *= lam
            Kl[1, 1] *= lam
            Knew = np.ascontiguousarray([[fx0 * lam, 0, W / 2.0], [0, fx0 * lam, H / 2.0], [0, 0, 1.0]],
                                        dtype=np.float64)
            rect = rc.rectify(raw, Kl, D, xi, Knew, (W, H), np.eye(3))
            p = rc.board_pose(rect, Knew, ids, obj_m)
            if p is not None:
                ratios[i, j] = p["dist"] / r_pred
        got = int(np.isfinite(ratios[i]).sum())
        print(f"  {it['id']}: LiDAR range from the camera {r_pred:.2f} m, detected at {got} of {len(lams)} focal scales")

    print(f"\n{'lambda':>7} {'central focal px':>17} {'detected':>9} {'median ratio':>13} {'min-max':>13}")
    med = np.full(len(lams), np.nan)
    for j, lam in enumerate(lams):
        col = ratios[:, j]
        ok = np.isfinite(col)
        if ok.any():
            med[j] = float(np.median(col[ok]))
            print(f"{lam:7.2f} {c_central*lam:17.0f} {int(ok.sum()):5d}/{len(items):<3d} {med[j]:13.3f} "
                  f"{col[ok].min():6.3f}-{col[ok].max():.3f}")
        else:
            print(f"{lam:7.2f} {c_central*lam:17.0f} {0:5d}/{len(items):<3d}")
    # where the median ratio crosses 1
    lam_star = None
    for j in range(len(lams) - 1):
        if np.isfinite(med[j]) and np.isfinite(med[j + 1]) and (med[j] - 1) * (med[j + 1] - 1) <= 0 and med[j] != med[j + 1]:
            lam_star = lams[j] + (1 - med[j]) / (med[j + 1] - med[j]) * (lams[j + 1] - lams[j])
            break
    print()
    if lam_star is None:
        print("The median ratio never crosses 1.00 in this range of lambda (or too few detections): widen "
              "--lmin/--lmax, or the markers were not detected.")
    else:
        print(f"lambda* = {lam_star:.3f}: camera distance equals LiDAR range")
        print(f"  implied central focal = {lam_star * c_central:.0f} px  (calibration says {c_central:.0f})")
        print("  for reference: lens 3 calibration 1200, thesis calibration 1225, lens 1/6 calibrations 945/920")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
