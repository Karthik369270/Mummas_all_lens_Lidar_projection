#!/usr/bin/env python3
"""
project_capture.py

Projects the LiDAR cloud of September calibration captures onto the rectified
lens 1 image with the extrinsic from calibrate_board.py, and writes pictures you
can look at.

What it actually does
    For each capture it takes the rectified image (cam_<id>.png) and the full
    LiDAR cloud (cam_<id>_pcd/lidar_<id>.txt) from the prep folder, moves the
    points into the camera frame with p_cam = R p_lidar + t, projects them with
    the pinhole intrinsics of the rectified image, and draws them coloured by
    range. Three pictures per capture:

      <id>_all.jpg    every point out to --max-range, half size
      <id>_far.jpg    only points beyond --far-min (default 10 m), on a dimmed
                      image: tree trunks, the parked car, the stool, anything that
                      has an edge you can compare
      <id>_board.jpg  full-resolution crop around the board with two outlines:
                      GREEN = the plate as the camera sees it (ArUco PnP),
                      RED   = the plate as the LiDAR template fit places it, moved
                      through the extrinsic. White dots are the LiDAR points on
                      the board.
    The board picture prints the pixel distance between the two outlines' corners.

How it helps the target
    It is the first look at the extrinsic as a picture instead of a residual. A
    rotation error of 1 degree is about 19 px at the 1085 px focal length of the
    106 degree rectified images, whatever the range, so the board offset in pixels
    is also roughly the offset you will see at 10 to 15 m. If the far picture shows
    the LiDAR edges of trunks and the car sitting on the image edges to within a few
    tens of pixels, the extrinsic is usable for the next step (a driving clip). If
    they are shifted, tell me which way and by how much.

What it does not do
    No occlusion handling: LiDAR points behind an object show through gaps, and the
    rig itself appears at the left of the image. These are static captures, so
    there is no timing or motion distortion. The people holding the board may move
    between the camera frame and the LiDAR sweep.

Usage (from the FAST-Calib folder)
    python project_capture.py --data data_sep22_scaled --extrinsic extrinsic_board.json ^
        --fx 1085.1 --fy 1085.1 --cx 1440 --cy 1920 --out-dir proj_check
(PowerShell: one line, or use the backtick.)
    Choose captures yourself with --ids s1790059046502,s1790059272351 ; otherwise
    --n (default 5) evenly spaced captures from the ones the solve kept.

Nothing here has been run on your data.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

import calibrate_board_v2 as cb


def project(P, R, t, fx, fy, cx, cy):
    Pc = P @ R.T + t
    z = Pc[:, 2]
    ok = z > 0.3
    u = np.full(len(P), np.nan)
    v = np.full(len(P), np.nan)
    u[ok] = fx * Pc[ok, 0] / z[ok] + cx
    v[ok] = fy * Pc[ok, 1] / z[ok] + cy
    return u, v


def colours(r, rmax):
    x = np.clip(r / rmax, 0, 1)
    return cv2.applyColorMap((x * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)


def draw_points(img, u, v, rng, rmax, radius, offset=(0, 0)):
    H, W = img.shape[:2]
    uu, vv = u - offset[0], v - offset[1]
    inside = np.isfinite(uu) & (uu >= 0) & (uu < W) & np.isfinite(vv) & (vv >= 0) & (vv < H)
    idx = np.flatnonzero(inside)
    idx = idx[np.argsort(-rng[idx])]                  # far first, near points end up on top
    cols = colours(rng[idx], rmax)
    for k, i in enumerate(idx):
        cv2.circle(img, (int(round(uu[i])), int(round(vv[i]))), radius,
                   tuple(int(x) for x in cols[k]), -1, cv2.LINE_AA)
    return len(idx)


def poly(img, uv, colour, thick, offset=(0, 0)):
    pts = np.array([[x - offset[0], y - offset[1]] for x, y in uv], np.float32).round().astype(np.int32)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, colour, thick, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(int(x) for x in p), thick * 2, colour, -1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--extrinsic", default="extrinsic_board.json")
    ap.add_argument("--fx", type=float, default=831.4)
    ap.add_argument("--fy", type=float, default=831.4)
    ap.add_argument("--cx", type=float, default=1440.0)
    ap.add_argument("--cy", type=float, default=1920.0)
    ap.add_argument("--ids-expected", default="42,55,68,81")
    ap.add_argument("--ids", default=None, help="comma-separated capture ids; default: --n from the extrinsic's captures_used")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-range", type=float, default=30.0)
    ap.add_argument("--far-min", type=float, default=10.0)
    ap.add_argument("--range-window", type=float, default=2.2)
    ap.add_argument("--min-rings", type=int, default=3)
    ap.add_argument("--min-match", type=float, default=0.75)
    ap.add_argument("--no-board-check", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("proj_check"))
    ap.add_argument("--tilt-max", type=float, default=0.0,
                    help="see calibrate_board.py --tilt-max")
    a = ap.parse_args()
    cb.TILT_MAX = a.tilt_max

    ext = json.loads(Path(a.extrinsic).read_text())
    R = np.array(ext["R"], float)
    t = np.array(ext["t"], float)
    K = np.array([[a.fx, 0, a.cx], [0, a.fy, a.cy], [0, 0, 1.0]])
    ids_exp = tuple(int(x) for x in a.ids_expected.split(","))
    if a.ids:
        cids = [x.strip() for x in a.ids.split(",")]
    else:
        used = list(ext.get("captures_used", []))
        pick = np.unique(np.linspace(0, len(used) - 1, min(a.n, len(used))).round().astype(int))
        cids = [used[i] for i in pick]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    print(f"extrinsic {a.extrinsic}: camera at {(-R.T @ t).round(3).tolist()} m in the LiDAR frame")
    print(f"projecting {len(cids)} captures with fx={a.fx}, fy={a.fy}, c=({a.cx}, {a.cy}) -> {a.out_dir}\n")
    print(f"{'capture':<16} {'points drawn':>12} {'board d (m)':>11} {'corner offset px (mean / max)':>30}")

    for cid in cids:
        png = a.data / f"cam_{cid}.png"
        txts = list((a.data / f"cam_{cid}_pcd").glob("*.txt"))
        img = cv2.imread(str(png), cv2.IMREAD_COLOR)
        if img is None or not txts:
            print(f"{cid:<16} image or cloud missing")
            continue
        cloud = np.loadtxt(txts[0])
        P = cloud[:, :3]
        r = np.linalg.norm(P, axis=1)
        keep = (r > 0.5) & (r < a.max_range)
        P, r = P[keep], r[keep]
        u, v = project(P, R, t, a.fx, a.fy, a.cx, a.cy)

        allimg = img.copy()
        n_all = draw_points(allimg, u, v, r, a.max_range, 4)
        cv2.imwrite(str(a.out_dir / f"{cid}_all.jpg"),
                    cv2.resize(allimg, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        far = (img * 0.55).astype(np.uint8)
        fm = r >= a.far_min
        draw_points(far, u[fm], v[fm], r[fm], a.max_range, 6)
        cv2.imwrite(str(a.out_dir / f"{cid}_far.jpg"),
                    cv2.resize(far, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

        board_txt, dtxt = "", ""
        if not a.no_board_check:
            cam, cmsg = cb.camera_board_pose(png, K, ids_exp)
            if cam is None:
                board_txt = f"camera: {cmsg}"
            else:
                f, lmsg = cb.lidar_board(cloud, cam["dist"], a.range_window, rng, a.min_rings, a.min_match)
                if f is None:
                    board_txt = f"lidar: {lmsg}"
                else:
                    # camera corners -> pixels (K); LiDAR corners -> camera frame -> pixels
                    cc = cam["corners"]
                    uvc = np.c_[a.fx * cc[:, 0] / cc[:, 2] + a.cx, a.fy * cc[:, 1] / cc[:, 2] + a.cy]
                    ul, vl = project(f["corners"], R, t, a.fx, a.fy, a.cx, a.cy)
                    uvl = np.c_[ul, vl]
                    off = np.linalg.norm(uvc - uvl, axis=1)
                    allp = np.vstack([uvc, uvl])
                    pad = 140
                    x0, y0 = int(allp[:, 0].min() - pad), int(allp[:, 1].min() - pad)
                    x1, y1 = int(allp[:, 0].max() + pad), int(allp[:, 1].max() + pad)
                    x0, y0 = max(x0, 0), max(y0, 0)
                    x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
                    crop = img[y0:y1, x0:x1].copy()
                    pb = f["pts3d"]
                    ub, vb = project(pb, R, t, a.fx, a.fy, a.cx, a.cy)
                    for x, y in zip(ub, vb):
                        if np.isfinite(x) and x0 <= x < x1 and y0 <= y < y1:
                            cv2.circle(crop, (int(round(x - x0)), int(round(y - y0))), 4, (255, 255, 255), -1, cv2.LINE_AA)
                    poly(crop, uvc, (0, 220, 0), 2, (x0, y0))
                    poly(crop, uvl, (0, 0, 255), 2, (x0, y0))
                    cv2.putText(crop, "green: camera", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2, cv2.LINE_AA)
                    cv2.putText(crop, "red: LiDAR via extrinsic", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.imwrite(str(a.out_dir / f"{cid}_board.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    board_txt = f"{off.mean():6.1f} / {off.max():5.1f}"
                    dtxt = f"{cam['dist']:.2f}"
        print(f"{cid:<16} {n_all:12d} {dtxt:>11} {board_txt:>30}")

    print(f"\npictures in {a.out_dir}. Look at the *_far.jpg first: do the LiDAR points of trunks, the car and the stool")
    print("sit on the same objects in the image? Then *_board.jpg: how far apart are the green and red outlines?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
