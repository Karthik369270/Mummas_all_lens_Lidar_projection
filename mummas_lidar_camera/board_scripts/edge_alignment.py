#!/usr/bin/env python3
"""
edge_alignment.py

Measures how well the extrinsic lines up with the SCENE (trees, car, posts, stool),
not the calibration board. No board, no new data: it uses the same static captures.

What it actually does
    1. In each LiDAR ring, finds depth jumps (neighbouring returns more than 0.8 m
       apart in range) that continue through at least 5 consecutive rings at the
       same azimuth, near side on the same side: vertical object silhouettes (a
       trunk, a post, the side of a tall vehicle). Depth jumps on leaves are
       scattered across rings and are dropped. --min-chain 4 keeps shorter ones. Only the nearer side of each jump is kept, between --rmin and --rmax
       (default 7 to 35 m), so the board and the vehicle are left out.
    2. Projects those edge points into the rectified image through the extrinsic.
    3. Scores each projection by the horizontal image gradient under it (a vertical
       silhouette in the world should sit on a vertical edge in the image), on a
       blurred image so the score is smooth over a few pixels.
    4. Repeats that for every horizontal image shift du of the whole projection
       (default +-60 px in 2 px steps) and adds the profiles of all captures given.
       The shift with the best score is the shift that would make the LiDAR edges
       sit best on the image edges. About 19 px is 1 degree at this focal length.
       Only edges that lie inside the image are used.

    Only the HORIZONTAL shift can be estimated. The edges found are vertical
    silhouettes (depth jumps along a ring), and a vertical edge says nothing about
    vertical position, so the pitch-like shift is not measured here. For that, use
    the board crops from project_capture.py.

How it helps the target
    It is a far-field test that does not depend on the board. If the extrinsic is
    right, the best shift is near (0, 0). If it is, say, (+14, -3) px, the LiDAR
    points need to move 14 px right and 3 px up, about 0.75 and 0.15 degrees: that
    is an estimate of the angular error of the extrinsic on scene structure at
    10 to 30 m, and I can turn it into a rotation correction.

How to read the contrast number
    contrast = best score / mean score over the shifts. Near 1.0 means the scene gave
    no clear answer (foliage has edges everywhere), so do not use the shift. Above
    about 1.15 with a single sharp peak is usable. The profile is printed so you can
    see whether the maximum is a clean peak or a plateau.

Usage (from the FAST-Calib folder)
    python edge_alignment.py --data data_sep22_scaled --extrinsic extrinsic_lens1_scaled_w08.json ^
        --fx 1085.1 --fy 1085.1 --cx 1440 --cy 1920 --ids s1790059046502,s1790059279417,s1790059624776
(PowerShell: one line, or use the backtick.)

Nothing here has been run on your data.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def lidar_edges(cloud, rmin, rmax, jump=0.8, max_daz_deg=0.8, min_chain=5, bin_deg=0.2):
    """Nearer-side points of range jumps between azimuth-neighbouring returns, ring by ring.
    A jump is kept only if it continues through at least min_chain CONSECUTIVE rings at the
    same azimuth (within one bin of 0.2 degrees) with the near side on the same side. A trunk,
    a post or a car side is such a vertical silhouette. Depth jumps on leaves are scattered
    across rings and fall out."""
    P = cloud[:, :3]
    ring = np.rint(cloud[:, 4]).astype(int) if cloud.shape[1] > 4 else np.zeros(len(P), int)
    pts, bins, rgs, sides = [], [], [], []
    for k in np.unique(ring):
        Q = P[ring == k]
        if len(Q) < 20:
            continue
        az = np.arctan2(Q[:, 1], Q[:, 0])
        o = np.argsort(az)
        Q, az = Q[o], az[o]
        r = np.linalg.norm(Q, axis=1)
        dr, daz = np.diff(r), np.diff(az)
        ok = (np.abs(dr) > jump) & (daz > 0) & (daz < np.radians(max_daz_deg))
        i = np.flatnonzero(ok)
        left_near = r[i] < r[i + 1]
        near = np.where(left_near, i, i + 1)
        rr = r[near]
        keep = (rr >= rmin) & (rr <= rmax)
        pts.append(Q[near][keep])
        bins.append(np.rint(np.degrees(az[near][keep]) / bin_deg).astype(int))
        rgs.append(np.full(int(keep.sum()), int(k)))
        sides.append(left_near[keep])
    if not pts:
        return np.zeros((0, 3))
    pts, bins, rgs, sides = np.vstack(pts), np.concatenate(bins), np.concatenate(rgs), np.concatenate(sides)
    if min_chain <= 1 or len(pts) == 0:
        return pts
    b0 = bins.min() - 2
    nb = int(bins.max() - b0 + 3)
    nr = int(rgs.max()) + 1
    occ = np.zeros((2, nr, nb), bool)                    # [side, ring, bin]
    occ[sides.astype(int), rgs, bins - b0] = True
    dil = occ.copy()
    dil[:, :, 1:] |= occ[:, :, :-1]
    dil[:, :, :-1] |= occ[:, :, 1:]
    chain = np.ones(len(pts), int)
    for n in range(len(pts)):
        sd, k, bb = int(sides[n]), int(rgs[n]), int(bins[n] - b0)
        j = k + 1
        while j < nr and dil[sd, j, bb]:
            chain[n] += 1
            j += 1
        j = k - 1
        while j >= 0 and dil[sd, j, bb]:
            chain[n] += 1
            j -= 1
    return pts[chain >= min_chain]


def project(P, R, t, fx, fy, cx, cy):
    Pc = P @ R.T + t
    z = Pc[:, 2]
    ok = z > 0.3
    u = np.full(len(P), np.nan)
    v = np.full(len(P), np.nan)
    u[ok] = fx * Pc[ok, 0] / z[ok] + cx
    v[ok] = fy * Pc[ok, 1] / z[ok] + cy
    return u, v


def sample(img, u, v):
    """Bilinear samples of img at (u, v). cv2.remap accepts at most 32767 rows, so work in chunks."""
    out = np.empty(len(u), np.float32)
    for i in range(0, len(u), 30000):
        m1 = u[i:i + 30000].astype(np.float32).reshape(-1, 1)
        m2 = v[i:i + 30000].astype(np.float32).reshape(-1, 1)
        out[i:i + 30000] = cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=0).ravel()
    return out


def score_profile(img_gx, u, v, shifts):
    return np.array([float(sample(img_gx, u + du, v).mean()) for du in shifts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--extrinsic", required=True)
    ap.add_argument("--fx", type=float, default=831.4)
    ap.add_argument("--fy", type=float, default=831.4)
    ap.add_argument("--cx", type=float, default=1440.0)
    ap.add_argument("--cy", type=float, default=1920.0)
    ap.add_argument("--ids", required=True, help="comma-separated capture ids")
    ap.add_argument("--rmin", type=float, default=7.0)
    ap.add_argument("--rmax", type=float, default=35.0)
    ap.add_argument("--jump", type=float, default=0.8)
    ap.add_argument("--min-chain", type=int, default=5, help="an edge must run through this many consecutive rings")
    ap.add_argument("--blur", type=float, default=6.0, help="image blur sigma, pixels")
    ap.add_argument("--span", type=int, default=60, help="horizontal shift half-range, pixels")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--save-overlay", default=None,
                    help="write a half-size picture per capture with the LiDAR edge points: RED where the extrinsic "
                         "puts them, GREEN moved by that capture's best shift; look at which sits on the image edges")
    ap.add_argument("--bands", type=int, default=3,
                    help="also score separately for this many left-to-right bands of the image (0 = off)")
    a = ap.parse_args()

    ext = json.loads(Path(a.extrinsic).read_text())
    R, t = np.array(ext["R"], float), np.array(ext["t"], float)
    shifts = np.arange(-a.span, a.span + 1, a.step, dtype=float)
    total = np.zeros(len(shifts))
    used = 0
    nb = max(a.bands, 0)
    band_tot = [np.zeros(len(shifts)) for _ in range(nb)]
    band_n = [0] * nb
    band_pts = [0] * nb
    band_u = [[1e9, -1e9] for _ in range(nb)]
    print(f"extrinsic {a.extrinsic}; edges between {a.rmin} and {a.rmax} m; horizontal shifts +-{a.span} px "
          f"(1 deg = {a.fx*np.pi/180:.0f} px)\n")
    for cid in [x.strip() for x in a.ids.split(",")]:
        png = a.data / f"cam_{cid}.png"
        txts = list((a.data / f"cam_{cid}_pcd").glob("*.txt"))
        img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
        if img is None or not txts:
            print(f"{cid}: image or cloud missing")
            continue
        cloud = np.loadtxt(txts[0])
        E = lidar_edges(cloud, a.rmin, a.rmax, a.jump, min_chain=a.min_chain)
        u, v = project(E, R, t, a.fx, a.fy, a.cx, a.cy)
        H, W = img.shape
        inside = np.isfinite(u) & (u > a.span) & (u < W - a.span) & (v > a.span) & (v < H - a.span)
        u, v = u[inside], v[inside]
        if len(u) < 30:
            print(f"{cid}: only {len(u)} edge points inside the image, skipped")
            continue
        blur = cv2.GaussianBlur(img, (0, 0), a.blur)
        gx = np.abs(cv2.Sobel(blur.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
        S = score_profile(gx, u, v, shifts)
        if not S.mean() > 0:
            print(f"{cid}: no image gradient under the projected edges (blank or featureless image?), skipped")
            continue
        i0 = int(np.argmin(np.abs(shifts)))
        print(f"{cid}: {len(u)} edge points inside the image; score at 0 shift {S[i0]:.2f}, best {S.max():.2f} "
              f"at du {shifts[int(np.argmax(S))]:+.0f} px, contrast {S.max()/S.mean():.2f}")
        total += S / S.mean()
        used += 1
        if a.save_overlay:
            best_du = float(shifts[int(np.argmax(S))])
            vis = cv2.resize(cv2.imread(str(png), cv2.IMREAD_COLOR), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            for x_, y_ in zip(u * 0.5, v * 0.5):
                cv2.circle(vis, (int(round(x_)), int(round(y_))), 3, (0, 0, 255), -1, cv2.LINE_AA)
            for x_, y_ in zip((u + best_du) * 0.5, v * 0.5):
                cv2.circle(vis, (int(round(x_)), int(round(y_))), 2, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.putText(vis, f"red: extrinsic as is   green: moved {best_du:+.0f} px", (12, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
            outp = Path(a.save_overlay)
            outp = outp.with_name(f"{outp.stem}_{cid}{outp.suffix or '.jpg'}")
            cv2.imwrite(str(outp), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"  overlay written: {outp}")
        if nb > 1:
            cut = np.quantile(u, np.linspace(0, 1, nb + 1))
            for b in range(nb):
                m = (u >= cut[b]) & ((u <= cut[b + 1]) if b == nb - 1 else (u < cut[b + 1]))
                if m.sum() < 30:
                    continue
                Sb = score_profile(gx, u[m], v[m], shifts)
                if Sb.mean() > 0:
                    band_tot[b] += Sb / Sb.mean()
                    band_n[b] += 1
                    band_pts[b] += int(m.sum())
                    band_u[b] = [min(band_u[b][0], float(u[m].min())), max(band_u[b][1], float(u[m].max()))]
    if used == 0:
        print("no capture could be used")
        return 1
    tn = total / used
    i0 = int(np.argmin(np.abs(shifts)))
    print("\ncombined score against horizontal shift du (1.00 = average over the shifts):")
    for k in range(0, len(shifts), max(1, int(round(6 / a.step)))):
        print(f"  du {shifts[k]:+4.0f} px  {tn[k]:5.2f}  " + "#" * int(round(tn[k] * 12)))
    du = shifts[int(np.argmax(tn))]
    print(f"\nbest shift: du {du:+.0f} px = {du/a.fx*180/np.pi:+.2f} deg across.  Score at zero shift {tn[i0]:.2f}, "
          f"at the best shift {tn.max():.2f}; contrast {tn.max():.2f}")
    if nb > 1 and any(band_n):
        print("\nthe same score, separately for left-to-right bands of the image (equal numbers of edge points):")
        print("  If one rotation error explains the shift, every band wants about the same du.")
        print("  If the lens model is the problem, the shift changes from band to band.")
        print(f"  {'band':>4} {'bearing from the lens axis':>28} {'edge pts':>9} {'best du':>8} {'contrast':>9}")
        for b in range(nb):
            if not band_n[b]:
                print(f"  {b+1:4d} {'too few points':>28}")
                continue
            tb = band_tot[b] / band_n[b]
            lo = math.degrees(math.atan((band_u[b][0] - a.cx) / a.fx))
            hi = math.degrees(math.atan((band_u[b][1] - a.cx) / a.fx))
            print(f"  {b+1:4d} {lo:+12.0f} to {hi:+4.0f} deg {band_pts[b]:12d} {shifts[int(np.argmax(tb))]:+7.0f} px "
                  f"{tb.max():8.2f}")
    print("A positive du means the LiDAR points would need to move RIGHT in the image to sit best on the edges.")
    print("The vertical shift is not estimated (vertical silhouettes do not constrain it).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
