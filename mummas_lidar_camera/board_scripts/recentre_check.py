#!/usr/bin/env python3
"""
recentre_check.py

Camera-only test. No LiDAR, no extrinsic.

Question: does the camera's distance to the board depend on WHERE in the lens
the board sits? In every usable capture the board is 40-46 degrees off the lens
axis, in the stretched part of the 120 degree rectified image. If the lens model
or the rectification is wrong there, the PnP distance is wrong there, and the
same board seen near the lens centre would give a different distance.

What it does, per capture
    1. Reads the RAW fisheye jpg, orients it exactly as prep_fastcalib.py does,
       and rectifies it with R = identity (what prep did). PnP gives distance d0
       and the direction of the board.
    2. Rectifies the same raw image again with a virtual camera turned part of
       the way (a = 0.5) and all the way (a = 1) toward the board, with a
       narrower view (--zoom, default 1.6 x the focal length) so the markers stay
       big enough to detect. At a = 1 the board sits at the centre of the image.
       PnP again, with the same matrix the image was rectified with.
    3. Compares distances, and the 3D board position after rotating back.

How to read it
    - d(a=1) / d(a=0) close to 1.00 (within about 2%): the camera model is
      consistent across the lens. The camera depth can be trusted, so look at
      the LiDAR side or elsewhere.
    - d(a=1) / d(a=0) well away from 1 (e.g. 1.10-1.20): the lens model or
      rectification is wrong off-axis, and d(a=1) is the better distance. Then
      compare d(a=1) with the LiDAR range.
    - The 'centre offset' column says how far the markers sit from the image
      centre at a = 1. It should be small (tens of px). If it is large, the
      rotation did not aim at the board; send me the output.

Usage (from the FAST-Calib folder; needs prep_fastcalib.py, calibrate_board.py)
    python recentre_check.py --src "E:\\CALIBRATION 22092026 CAM LIDAR FINAL\\session_20260922_120303\\L1_lens1\\raw" ^
        --omni "F:\\Karthik_Lidar\\offset_correction\\CALIBRATION\\FINAL_Intrinsics\\lens1_calibration_omni.json" ^
        --from-cache sweep_cache.pkl
(PowerShell: put it on one line, or use the backtick.)

--from-cache uses the 17 capture ids that sweep_focal.py saved. Without it all
cam_s*.jpg in --src are tried. Add --save-dir folder to write the recentred
images so you can look at them.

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


def rectify(img, K, D, xi, Knew, size, R):
    m1, m2 = cv2.omnidir.initUndistortRectifyMap(
        K, D, xi, np.ascontiguousarray(R, dtype=np.float64), Knew, size,
        cv2.CV_32FC1, cv2.omnidir.RECTIFY_PERSPECTIVE)
    return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def board_pose(rect, Knew, ids_expected, obj_m):
    """PnP on the four marker centres (same labelling and solver as
    calibrate_board.camera_board_pose). Returns dict or None."""
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    corners, ids = cb._aruco_detect(gray)
    if ids is None or len(ids) == 0:
        return None
    ids = ids.flatten()
    sel = [i for i, m in enumerate(ids) if int(m) in ids_expected]
    if len(sel) < 4:
        return None
    sel = sel[:4]
    cen = np.array([cb._centre(corners[i].reshape(4, 2).astype(float)) for i in sel])
    order = np.argsort(cen[:, 1])
    top, bot = order[:2], order[2:]
    top = top[np.argsort(cen[top, 0])]
    bot = bot[np.argsort(cen[bot, 0])]
    img = cen[[top[0], top[1], bot[0], bot[1]]]            # TL TR BL BR
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj_m, img, Knew, None, flags=cv2.SOLVEPNP_IPPE)
    best = []
    for rv, tv in zip(rvecs, tvecs):
        pr, _ = cv2.projectPoints(obj_m, rv, tv, Knew, None)
        e = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, axis=1))))
        best.append((e, rv, tv))
    best.sort(key=lambda t: t[0])
    e, rv, tv = best[0]
    t = tv.reshape(3)
    return dict(t=t, dist=float(np.linalg.norm(t)), reproj=e, centre_px=img.mean(0))


def aim_rotation(d):
    """Rotation whose rows are the virtual camera axes, so that R @ d = (0, 0, 1)."""
    z = d / np.linalg.norm(d)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.array([x, y, z])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="raw folder holding cam_s*.jpg")
    ap.add_argument("--omni", required=True, type=Path)
    ap.add_argument("--fov", type=float, default=120.0)
    ap.add_argument("--zoom", type=float, default=1.6,
                    help="focal-length factor for the aimed views (the board is centred, so a narrower "
                         "view keeps the markers big enough to detect; PnP uses the same matrix)")
    ap.add_argument("--ids", default="42,55,68,81")
    ap.add_argument("--from-cache", default=None, help="sweep_cache.pkl from sweep_focal.py")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-dir", type=Path, default=None)
    a = ap.parse_args()

    ids = tuple(int(x) for x in a.ids.split(","))
    K, D, xi, wh = prep.load_omni(a.omni)
    W, H = wh
    fx = (W / 2) / np.tan(np.radians(a.fov) / 2)
    Knew = np.ascontiguousarray([[fx, 0, W / 2.0], [0, fx, H / 2.0], [0, 0, 1.0]], dtype=np.float64)
    Kzoom = Knew.copy()
    Kzoom[0, 0] *= a.zoom
    Kzoom[1, 1] *= a.zoom
    obj_m = cb._xyz0(cb.MARKER_XY)
    centre = np.array([W / 2.0, H / 2.0])

    files = {}
    for p in a.src.iterdir():
        m = re.match(r"cam_(s\d+)\.(jpg|jpeg|png)$", p.name, re.I)
        if m:
            files[m.group(1)] = p
    if a.from_cache:
        keys = [it["id"] for it in pickle.loads(Path(a.from_cache).read_bytes())]
        keys = [k for k in keys if k in files]
    else:
        keys = sorted(files)
    if a.limit:
        keys = keys[:a.limit]
    if a.save_dir:
        a.save_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(keys)} captures; rectified focal {fx:.1f} px (aimed views {fx*a.zoom:.1f} px), centre ({W/2:.0f}, {H/2:.0f})\n")
    print(f"{'capture':<16} {'d(a=0)':>7} {'d(a=.5)':>8} {'d(a=1)':>7} {'d1/d0':>6} "
          f"{'3D shift cm':>11} {'centre offset px':>17} {'reproj px a0/a1':>16}")

    ratios, shifts = [], []
    for k in keys:
        raw = cv2.imread(str(files[k]), cv2.IMREAD_COLOR)
        if raw is None:
            continue
        raw, note = prep.orient(raw, (W, H))
        if raw is None:
            print(f"{k:<16} orientation failed: {note}")
            continue
        p0 = board_pose(rectify(raw, K, D, xi, Knew, (W, H), np.eye(3)), Knew, ids, obj_m)
        if p0 is None:
            print(f"{k:<16} markers not found in the standard rectification")
            continue
        u0 = p0["t"] / p0["dist"]
        out = {0.0: p0}
        for frac in (0.5, 1.0):
            d_aim = frac * u0 + (1 - frac) * np.array([0.0, 0.0, 1.0])
            Ra = aim_rotation(d_aim)
            best = None
            for pass_R in (Ra, Ra.T):          # OpenCV's direction convention is checked, not assumed
                rect = rectify(raw, K, D, xi, Kzoom, (W, H), pass_R)
                p = board_pose(rect, Kzoom, ids, obj_m)
                if p is None:
                    continue
                off = float(np.linalg.norm(p["centre_px"] - centre))
                if best is None or off < best[0]:
                    best = (off, p, pass_R, rect)
            if best is None:
                continue
            off, p, pass_R, rect = best
            p["t_orig"] = pass_R.T @ p["t"]    # back into the standard camera frame
            p["off"] = off
            out[frac] = p
            if a.save_dir and frac == 1.0:
                cv2.imwrite(str(a.save_dir / f"cam_{k}_recentred.png"), rect)
        d0 = out[0.0]["dist"]
        d5 = out[0.5]["dist"] if 0.5 in out else float("nan")
        if 1.0 not in out:
            print(f"{k:<16} {d0:7.2f} {d5:8.2f}   markers not found when aimed at the board")
            continue
        d1 = out[1.0]["dist"]
        shift = float(np.linalg.norm(out[1.0]["t_orig"] - p0["t"])) * 100
        ratios.append(d1 / d0)
        shifts.append(shift)
        print(f"{k:<16} {d0:7.2f} {d5:8.2f} {d1:7.2f} {d1/d0:6.3f} {shift:11.1f} "
              f"{out[1.0]['off']:17.0f} {p0['reproj']:7.2f}/{out[1.0]['reproj']:.2f}")

    if not ratios:
        print("\nNo capture gave a result at both aims.")
        return 1
    r = np.array(ratios)
    print(f"\n{len(r)} captures: d(a=1)/d(a=0) median {np.median(r):.3f}, "
          f"range {r.min():.3f}-{r.max():.3f}; median 3D shift {np.median(shifts):.1f} cm")
    print("1.00 -> the camera depth is the same wherever the board sits in the lens.")
    print("Away from 1 -> the lens model or rectification is wrong off-axis; d(a=1) is then the better distance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
