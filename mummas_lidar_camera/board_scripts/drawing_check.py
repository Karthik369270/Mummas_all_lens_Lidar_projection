#!/usr/bin/env python3
"""
drawing_check.py

Uses the vehicle drawing (IIT_M_MAIN_ASSY 3 WHEELER) to pin down the part of the
extrinsic we can measure directly: where the camera sits relative to LiDAR 1.

From the drawing (top view, mm)
    LiDAR 2 -> LiDAR 1 across the vehicle : 258.69 + 233.04 + 494.27 = 986.0
    camera centre -> LiDAR 1 across       : 494.27 (the camera is on the vehicle centreline)
    camera centre vs the LiDAR line fore/aft: 59.75 aft of it (forward = up in the drawing)
    camera lens mark above the LiDAR centre: 37.70 (elevation view)
  In the LiDAR 1 frame (x forward, y left, z up):  camera = (-0.060, +0.494, +0.038) m
  Reading uncertainty about +-5 cm. Lens 1's optical centre is also a few cm away
  from the camera body's axis (the Pro 2 has six lenses round a sphere).

Why this matters
    The last solve let the translation float, and it came out as
    (+1.43, +0.76, +0.12) m: 1.5 m from the drawing, mostly straight ahead, which
    is along the direction to the board. A free translation can soak up a depth
    disagreement between camera and LiDAR, so it hid the disagreement. With the
    translation fixed to the drawing, a camera range that is short shows up
    directly. A 5 cm translation error at 10-15 m range costs only about 0.3 deg,
    so the drawing is accurate enough to fix it.

What it does (reads sweep_cache.pkl written by sweep_focal.py, so it is fast)
    1. RANGE TABLE. For every capture: the LiDAR range to the board centre seen
       from the drawing's camera position, against the camera's PnP distance.
       This needs no rotation and no solve. A straight-line fit of camera
       distance against LiDAR range separates a SCALE error (slope below 1,
       intercept near 0) from an OFFSET (slope near 1, intercept away from 0).
    2. FIXED-TRANSLATION SWEEP. Rotation-only solve with the translation fixed to
       the drawing, for a grid of camera focal scales k. Residual, and the
       distance ratio, per k.
    3. CONVENTION CHECK. The whole analysis repeated with the drawing's fore/aft and
       left/right signs flipped. It shows how much the answer depends on which side
       of LiDAR 1 the camera is on, which matters whenever the board is to the side
       of the vehicle (as for lens 5).

How to read it
    - Range ratio near 0.82 with intercept near 0, and a sharp residual minimum
      at one k (about 1.2) with a few cm residual: the camera depth is short by a
      scale factor, the focal length of the rectified image is the problem, and
      the rotation can then be solved with the drawing translation.
    - Ratio near 1.00: the camera depth is fine, so the earlier disagreement came
      from the free translation, and the rotation-only solve at k = 1 is the
      answer. Look at its residual.
    - Residual large at every k and every sign: neither explains it; send me the
      output.

Usage (from the FAST-Calib folder, after sweep_focal.py has written sweep_cache.pkl)
    python drawing_check.py
    python drawing_check.py --cam-pos "-0.06,0.494,0.038"

Nothing here has been run on your data.
"""

from __future__ import annotations

import argparse
import itertools
import pickle
from pathlib import Path

import numpy as np

import calibrate_board as cb
import sweep_focal as sf


def wahba(Ac, B, w):
    """Rotation R minimising sum w |B - R Ac|^2 (no translation to solve)."""
    H = (Ac * w[:, None]).T @ B
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def solve_fixed(items, c, K0, k, obj_m, obj_c):
    K = K0.copy()
    K[0, 0] *= k
    K[1, 1] *= k
    A_l, B_l, w_l = [], [], []
    for it in items:
        B, _ = sf.pose_corners(it["img"], K, obj_m, obj_c)
        A_l.append(it["A"] - c)
        B_l.append(B)
        w_l.append([it["w"]] * 4)
    A, B, w = np.vstack(A_l), np.vstack(B_l), np.concatenate(w_l)
    R = wahba(A, B, w)
    res = np.sqrt(((A @ R.T - B) ** 2).sum(1).reshape(-1, 4).mean(1))
    cam_d = np.array([np.linalg.norm(b.mean(0)) for b in B_l])
    pred_d = np.array([np.linalg.norm(a.mean(0)) for a in A_l])
    return R, res, cam_d, pred_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="sweep_cache.pkl")
    ap.add_argument("--cam-pos", default="-0.060,0.494,0.038",
                    help="camera position in the LiDAR 1 frame, metres: x forward, y left, z up")
    ap.add_argument("--fx", type=float, default=831.4)
    ap.add_argument("--fy", type=float, default=831.4)
    ap.add_argument("--cx", type=float, default=1440.0)
    ap.add_argument("--cy", type=float, default=1920.0)
    ap.add_argument("--mx", type=float, default=0.55)
    ap.add_argument("--my", type=float, default=0.35)
    ap.add_argument("--kmin", type=float, default=0.80)
    ap.add_argument("--kmax", type=float, default=1.80)
    ap.add_argument("--kstep", type=float, default=0.05)
    a = ap.parse_args()

    items = pickle.loads(Path(a.cache).read_bytes())
    c = np.array([float(x) for x in a.cam_pos.split(",")])
    K0 = np.array([[a.fx, 0, a.cx], [0, a.fy, a.cy], [0, 0, 1.0]])
    mxy = np.array([[-a.mx, a.my], [a.mx, a.my], [-a.mx, -a.my], [a.mx, -a.my]])
    obj_m, obj_c = cb._xyz0(mxy), cb._xyz0(cb.CORNERS_XY)
    print(f"{len(items)} captures from {a.cache}; camera fixed at ({c[0]:+.3f}, {c[1]:+.3f}, {c[2]:+.3f}) m "
          f"in the LiDAR 1 frame\n")

    # ---- 1. range table, no rotation, no solve ----------------------------
    print("1. RANGE TABLE  (no rotation, no solve)")
    print(f"   {'capture':<16} {'LiDAR range':>11} {'seen from camera':>17} {'camera PnP dist':>16} {'ratio':>6} "
          f"{'azimuth deg':>11}")
    rows = []
    for it in items:
        cen = it["A"].mean(0)
        r_l = float(np.linalg.norm(cen))
        r_c = float(np.linalg.norm(cen - c))
        _, d_cam = sf.pose_corners(it["img"], K0, obj_m, obj_c)
        az = float(np.degrees(np.arctan2(cen[1], cen[0])))
        rows.append((r_c, d_cam))
        print(f"   {it['id']:<16} {r_l:11.2f} {r_c:17.2f} {d_cam:16.2f} {d_cam/r_c:6.3f} {az:11.1f}")
    rc = np.array([r[0] for r in rows])
    dc = np.array([r[1] for r in rows])
    slope, icpt = np.polyfit(rc, dc, 1)
    print(f"\n   camera distance / LiDAR range: median {np.median(dc/rc):.3f}, "
          f"range {np.min(dc/rc):.3f}-{np.max(dc/rc):.3f}")
    print(f"   straight-line fit  camera = {slope:.3f} x LiDAR {icpt:+.2f} m")
    print("   slope well below 1 with intercept near 0 -> a scale error.")
    print("   slope near 1 with intercept away from 0  -> a fixed offset.")
    print("   ratio near 1.00 -> the camera depth is right.\n")

    # ---- 2. fixed-translation sweep ---------------------------------------
    print("2. ROTATION-ONLY SOLVE, translation fixed to the drawing, focal scale k swept")
    print(f"   {'k':>6} {'f_eff':>7} {'residual cm (median/max)':>26} {'cam dist / range':>17}")
    ks = np.arange(a.kmin, a.kmax + a.kstep / 2, a.kstep)
    table = []
    for k in ks:
        R, res, cam_d, pred_d = solve_fixed(items, c, K0, k, obj_m, obj_c)
        table.append((k, float(np.median(res)), float(res.max()), float(np.median(cam_d / pred_d))))
    best = min(table, key=lambda t: t[1])
    for k, rm, rx, rt in table:
        mark = "  <-- smallest residual" if (k, rm, rx, rt) == best else ""
        print(f"   {k:6.3f} {a.fx*k:7.1f} {rm*100:14.1f} /{rx*100:6.1f}    {rt:17.3f}{mark}")
    # refine
    fine = []
    for k in np.arange(best[0] - a.kstep, best[0] + a.kstep + 0.0026, 0.01):
        R, res, cam_d, pred_d = solve_fixed(items, c, K0, k, obj_m, obj_c)
        fine.append((k, float(np.median(res)), float(res.max()), float(np.median(cam_d / pred_d))))
    b2 = min(fine, key=lambda t: t[1])
    print(f"\n   best k = {b2[0]:.2f}  ->  f_eff = {a.fx*b2[0]:.1f} px; residual {b2[1]*100:.1f} cm median, "
          f"{b2[2]*100:.1f} max; camera distance / range = {b2[3]:.3f}")
    r1 = [t for t in table if abs(t[0] - 1.0) < 1e-6]
    if r1:
        print(f"   at k = 1 (as is): residual {r1[0][1]*100:.1f} cm median")

    # ---- 3. convention check ----------------------------------------------
    print("\n3. CONVENTION CHECK: how the answer depends on which side of LiDAR 1 the camera is")
    print("   The k sweep is redone for each reading of the drawing. The range ratio at k = 1 is the")
    print("   number to look at when the board is to the SIDE of the vehicle: the camera's left/right")
    print("   offset (0.49 m) then changes the range by up to about 0.9 m.")
    print(f"   {'camera position tried':<30} {'ratio at k=1':>12} {'best k':>7} {'residual cm':>12} {'ratio at best k':>16}")
    for sx, sy in itertools.product((1, -1), (1, -1)):
        cc = np.array([c[0] * sx, c[1] * sy, c[2]])
        cen = [it["A"].mean(0) for it in items]
        r_k1 = float(np.median([sf.pose_corners(it["img"], K0, obj_m, obj_c)[1] / np.linalg.norm(m - cc)
                                for it, m in zip(items, cen)]))
        best_s = None
        for k in np.arange(a.kmin, a.kmax + 0.0026, 0.01):
            R, res, cam_d, pred_d = solve_fixed(items, cc, K0, k, obj_m, obj_c)
            t = (float(np.median(res)), k, float(np.median(cam_d / pred_d)))
            if best_s is None or t[0] < best_s[0]:
                best_s = t
        tag = "  <-- as read from the drawing" if (sx, sy) == (1, 1) else ""
        print(f"   ({cc[0]:+.3f}, {cc[1]:+.3f}, {cc[2]:+.3f})   {r_k1:12.3f} {best_s[1]:7.2f} "
              f"{best_s[0]*100:12.1f} {best_s[2]:16.3f}{tag}")
    print("\n   With few or near-identical captures the residual cannot choose between the readings,")
    print("   because k and the rotation absorb the difference. Use the ratio column and settle the")
    print("   side from the vehicle itself: is LiDAR 1 on the vehicle's left or right, facing forward?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
