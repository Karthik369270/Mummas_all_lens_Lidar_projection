#!/usr/bin/env python3
"""
sweep_focal.py

Question: is the camera side placing the boards at the wrong depth because the
focal length used for PnP (fx = 831.4 for the --fov 120 rectified image) is not
the focal length the rectified image really has?

Why this test exists
    A wrong focal length changes the camera's DEPTH for the board and (almost)
    nothing else: lateral position X = (u - cx) * marker_size / pixel_size does
    not depend on f. The board's own shape stays metric (1.4 x 1.0 m) because it
    comes from the drawing. That matches the pattern in the last run: residual
    nearly all in camera z, y near 0, growing with distance.

    The free-scale check in calibrate_board.py cannot detect this, because it
    scales the board's shape along with the positions, and the shape is metric
    on both sides. This script scales only the camera focal length.

What it does
    1. Runs the normal camera + LiDAR detection once (k = 1) and caches the
       LiDAR corners and the four marker pixel centres of every capture that
       passes. Later runs read the cache and take seconds.
    2. For each k in a grid, redoes the PnP with fx = fy = 831.4 * k and the
       pooled solve, and prints residual, camera position in the LiDAR frame,
       pair-distance ratio and normal-angle difference.
    3. Reports the k with the smallest residual and the focal length it implies.

How to read it
    - Residual falls sharply to a few cm at one k, and the camera position in the
      LiDAR frame becomes plausible (under about 1 m): the focal length (or the
      rectification that produced it) is the problem. f_eff = 831.4 * k.
    - Residual stays near 18 cm for every k: the cause is elsewhere. Do not
      change anything on the strength of this test.
    - Compare f_eff with 1940.9 / (1 + 1.0545) = 944.7 (the Mei-model central
      focal length of lens 1). If the best f_eff lands near it, look at how
      prep_fastcalib.py builds the rectified image.

Usage (run from the FAST-Calib folder, next to calibrate_board.py)
    python sweep_focal.py --data data_sep22_fov120
    python sweep_focal.py --data data_sep22_fov120 --kmin 0.9 --kmax 1.4
    python sweep_focal.py --data data_sep22_fov120 --refresh     (redo detection)
    python sweep_focal.py --data data_sep22_fov120 --mx 0.545 --my 0.345

Nothing here has been run on your data.
"""

from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path

import numpy as np

import calibrate_board_v2 as cb


# --------------------------------------------------------------------------
# camera: marker pixel centres, once per capture
# --------------------------------------------------------------------------
def marker_pixels(png, ids_expected):
    """Four marker centres in the image, ordered TL TR BL BR (same labelling as
    calibrate_board.camera_board_pose). None if they are not all found."""
    import cv2
    gray = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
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
    return cen[[top[0], top[1], bot[0], bot[1]]]


def pose_corners(img, K, obj_m, obj_c):
    """PnP (IPPE, lowest reprojection error) -> board corners in the camera frame."""
    import cv2
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj_m, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    best = []
    for rv, tv in zip(rvecs, tvecs):
        pr, _ = cv2.projectPoints(obj_m, rv, tv, K, None)
        e = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, axis=1))))
        best.append((e, rv, tv))
    best.sort(key=lambda t: t[0])
    _, rv, tv = best[0]
    R, _ = cv2.Rodrigues(rv)
    t = tv.reshape(3)
    return (R @ obj_c.T).T + t, float(np.linalg.norm(t))


# --------------------------------------------------------------------------
# detection stage (slow, cached)
# --------------------------------------------------------------------------
def detect_stage(a, K0, ids):
    cache = Path(a.cache)
    if cache.exists() and not a.refresh:
        items = pickle.loads(cache.read_bytes())
        print(f"read {len(items)} cached captures from {cache}\n")
        return items
    data = Path(a.data)
    rng = np.random.default_rng(a.seed)
    pngs = sorted(data.glob("cam_s*.png"))
    items = []
    print(f"detecting on {len(pngs)} captures (once; result is cached to {cache})\n")
    for png in pngs:
        cid = png.stem.replace("cam_", "")
        cam, cmsg = cb.camera_board_pose(png, K0, ids)       # same acceptance rule as the main script
        if cam is None:
            continue
        txt = list((data / f"cam_{cid}_pcd").glob("*.txt"))
        if not txt:
            continue
        f, lmsg = cb.lidar_board(np.loadtxt(txt[0]), cam["dist"], a.range_window, rng,
                                 a.min_rings, a.min_match)
        if f is None:
            continue
        img = marker_pixels(png, ids)
        if img is None:
            continue
        w = 1.0 / (0.02 ** 2 + (1.25 * f["sd_v"]) ** 2)
        items.append(dict(id=cid, img=img, A=f["corners"], w=w, d_cam=cam["dist"]))
        print(f"  {cid}  kept  d_cam {cam['dist']:.2f} m  match {f['match']*100:.0f}%")
    cache.write_bytes(pickle.dumps(items))
    print(f"\n{len(items)} captures cached\n")
    return items


# --------------------------------------------------------------------------
# one value of k
# --------------------------------------------------------------------------
def analyse(items, K0, k, obj_m, obj_c):
    K = K0.copy()
    K[0, 0] *= k
    K[1, 1] *= k
    A_l, B_l, dist = [], [], []
    for it in items:
        B, d = pose_corners(it["img"], K, obj_m, obj_c)
        A_l.append(it["A"])
        B_l.append(B)
        dist.append(d)
    A, B = np.vstack(A_l), np.vstack(B_l)
    w = np.concatenate([[it["w"]] * 4 for it in items])
    R, t = cb.kabsch(A, B, w)
    res = np.sqrt(((A @ R.T + t - B) ** 2).sum(1).reshape(-1, 4).mean(1))
    cam_pos = -R.T @ t

    def nrm(c4):
        n = np.cross(c4[1] - c4[0], c4[3] - c4[0])
        return n / np.linalg.norm(n)

    cl = np.array([a_.mean(0) for a_ in A_l])
    cm = np.array([b_.mean(0) for b_ in B_l])
    nl = np.array([nrm(a_) for a_ in A_l])
    nc = np.array([nrm(b_) for b_ in B_l])
    ang = lambda x, y: math.degrees(math.acos(np.clip(np.dot(x, y), -1, 1)))
    rat, dang = [], []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            dl = float(np.linalg.norm(cl[i] - cl[j]))
            if dl > 0.4:
                rat.append(float(np.linalg.norm(cm[i] - cm[j])) / dl)
                dang.append(ang(nc[i], nc[j]) - ang(nl[i], nl[j]))
    return dict(k=k, res_med=float(np.median(res)), res_max=float(res.max()),
                cam_pos=cam_pos, ratio=float(np.median(rat)) if rat else float("nan"),
                dang=float(np.median(dang)) if dang else float("nan"),
                d_med=float(np.median(dist)))


def show(rows, f0):
    print(f"{'k':>6} {'f_eff':>7} {'cam dist':>8} {'residual cm':>13} {'camera position in LiDAR frame (m)':>38} "
          f"{'|pos|':>6} {'pair ratio':>10} {'normal diff':>11}")
    best = min(rows, key=lambda r: r["res_med"])
    for r in rows:
        p = r["cam_pos"]
        mark = "  <-- smallest residual" if r is best else ""
        print(f"{r['k']:6.3f} {f0*r['k']:7.1f} {r['d_med']:8.2f} {r['res_med']*100:6.1f}/{r['res_max']*100:5.1f} "
              f"   [{p[0]:7.3f} {p[1]:7.3f} {p[2]:7.3f}] {np.linalg.norm(p):8.2f} "
              f"{r['ratio']:10.3f} {r['dang']:+10.1f}{mark}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--fx", type=float, default=831.4)
    ap.add_argument("--fy", type=float, default=831.4)
    ap.add_argument("--cx", type=float, default=1440.0)
    ap.add_argument("--cy", type=float, default=1920.0)
    ap.add_argument("--ids", default="42,55,68,81")
    ap.add_argument("--mx", type=float, default=0.55, help="marker centre half-spacing across (m)")
    ap.add_argument("--my", type=float, default=0.35, help="marker centre half-spacing down (m)")
    ap.add_argument("--kmin", type=float, default=0.80)
    ap.add_argument("--kmax", type=float, default=1.40)
    ap.add_argument("--kstep", type=float, default=0.04)
    ap.add_argument("--range-window", type=float, default=2.2)
    ap.add_argument("--min-rings", type=int, default=3)
    ap.add_argument("--min-match", type=float, default=0.75)
    ap.add_argument("--cache", default="sweep_cache.pkl")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tilt-max", type=float, default=0.0,
                    help="see calibrate_board.py --tilt-max")
    a = ap.parse_args()
    cb.TILT_MAX = a.tilt_max

    K0 = np.array([[a.fx, 0, a.cx], [0, a.fy, a.cy], [0, 0, 1.0]])
    ids = tuple(int(x) for x in a.ids.split(","))
    items = detect_stage(a, K0, ids)
    if len(items) < 4:
        print("Too few captures survived detection to sweep.")
        return 1

    mxy = np.array([[-a.mx, a.my], [a.mx, a.my], [-a.mx, -a.my], [a.mx, -a.my]])
    obj_m, obj_c = cb._xyz0(mxy), cb._xyz0(cb.CORNERS_XY)

    ks = np.arange(a.kmin, a.kmax + a.kstep / 2, a.kstep)
    print("coarse sweep (fx = fy = {:.1f} * k)\n".format(a.fx))
    rows = [analyse(items, K0, k, obj_m, obj_c) for k in ks]
    best = show(rows, a.fx)

    lo, hi = best["k"] - a.kstep, best["k"] + a.kstep
    print("\nfine sweep around the best value\n")
    rows2 = [analyse(items, K0, k, obj_m, obj_c) for k in np.arange(lo, hi + 0.0026, 0.005)]
    best2 = show(rows2, a.fx)

    f_eff = a.fx * best2["k"]
    print(f"\nbest k = {best2['k']:.3f}  ->  f_eff = {f_eff:.1f} px  "
          f"(assumed {a.fx:.1f}; Mei central focal 1940.9/(1+1.0545) = 944.7)")
    print(f"residual at k = 1: {rows[int(np.argmin(np.abs(ks - 1.0)))]['res_med']*100:.1f} cm   "
          f"at best k: {best2['res_med']*100:.1f} cm")
    if best2["res_med"] > 0.08:
        print("The residual stays large at every k: a focal-length error does not explain it.")
    print("A big drop only counts if the camera position in the LiDAR frame also becomes physically plausible.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
