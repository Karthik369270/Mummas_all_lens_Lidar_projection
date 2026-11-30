#!/usr/bin/env python3
"""
lidar_pair_frame.py

Finds which frame mapping (yaw / mirror) of the VLP-16 output matches your decoder's
frame, using only the two LiDARs. No camera, no image, no board.

The idea
    Your January calibration says where LiDAR 2 sits relative to LiDAR 1, in your decoder's
    frame: translation (-0.1239, 0.9365, -0.0125) m, about 1.3 degrees of yaw. That is a
    measured fact (five repeats, sub-centimetre). If a candidate mapping is right, then
    LiDAR 2's cloud moved by that transform lies on the same building faces, poles and
    parked cars as LiDAR 1's cloud. If the mapping is wrong, the 0.94 m baseline points the
    wrong way and the two clouds miss each other by a metre or more.

What it actually does
    Reads the same stationary window from both pcaps (LiDAR 1 on UDP port 2368, LiDAR 2 on
    2369), decodes them with the same code, and for each of the 8 candidate mappings
    measures how much of LiDAR 2's cloud, after the January transform, falls within 0.25 m
    of LiDAR 1's cloud. Only right-handed frames are tried (4 candidates): the extrinsic solve needs one. The ground and the rig are left out (only points between 5 and
    30 m, more than 1.2 m above the ground). Because the sign of the 1.3 degree yaw and the
    direction of the "L2 to L1" transform are not certain, all four variants are tried and
    the best one is reported.

How it helps the target
    It fixes the frame the extrinsic lives in, so the camera test stops depending on
    eyeballing a contact sheet. The result is a class of two mappings that cannot be told
    apart by this test: a mapping and the same mapping turned by 180 degrees (with the
    transform direction reversed) look identical. The camera picture, or the answer to
    "is LiDAR 1 on the right or left", then picks one of the two.

Usage (from the FAST-Calib folder; needs make_stop_capture.py and scipy)
    python lidar_pair_frame.py ^
      --pcap1 "F:\\...\\clip_20260721_072016_1784598666\\lidar_1_clip.pcap" ^
      --pcap2 "F:\\...\\clip_20260721_072016_1784598666\\lidar_2_clip.pcap"
(PowerShell: one line, or use the backtick.)

Nothing here has been run on your data.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

import make_stop_capture as ms

T_JAN = np.array([-0.1239, 0.9365, -0.0125])
YAW_JAN_DEG = 1.3


def rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def window_cloud(path, port, t0, seconds):
    pk = [np.frombuffer(p, np.uint8) for t, p in ms.read_pcap_packets(path, port=port, t_end=t0 + seconds) if t >= t0]
    if not pk:
        raise SystemExit(f"no data packets on port {port} in {path} between {t0} and {t0 + seconds} s")
    P, inten, ring = ms.decode(np.array(pk))
    return P


def usable(Q, rmin=5.0, rmax=30.0, zmin=-1.2, limit=60000, rng=None):
    r = np.linalg.norm(Q, axis=1)
    m = (r > rmin) & (r < rmax) & (Q[:, 2] > zmin)
    Q = Q[m]
    if len(Q) > limit:
        Q = Q[(rng or np.random.default_rng(0)).choice(len(Q), limit, replace=False)]
    return Q


def pair_scores(native1, native2, radius=0.25, mirrors=False):
    """Returns one row per candidate: (yaw, mirror, best variant name, fraction within radius, median NN distance)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    rows = []
    for yaw, mirror in ms.candidates(mirrors):
        A = usable(ms.to_rig_frame(native1, yaw, mirror), rng=rng)
        B = usable(ms.to_rig_frame(native2, yaw, mirror), rng=rng)
        if len(A) < 2000 or len(B) < 2000:
            rows.append((yaw, mirror, "-", float("nan"), float("nan")))
            continue
        tree = cKDTree(A)
        best = None
        for direction in ("T", "T inverse"):
            for ysign in (+1, -1):
                R = rz(ysign * YAW_JAN_DEG)
                t = T_JAN
                if direction == "T inverse":
                    R, t = R.T, -R.T @ T_JAN
                d, _ = tree.query(B @ R.T + t, k=1)
                frac = float((d < radius).mean())
                if best is None or frac > best[1]:
                    best = (f"{direction}, yaw {ysign * YAW_JAN_DEG:+.1f}", frac, float(np.median(d)))
        rows.append((yaw, mirror, best[0], best[1], best[2]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap1", required=True)
    ap.add_argument("--pcap2", required=True)
    ap.add_argument("--port1", type=int, default=2368)
    ap.add_argument("--port2", type=int, default=2369)
    ap.add_argument("--t0", type=float, default=2.0)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--with-mirror", action="store_true", help="also test the 4 mirrored (left-handed) frames")
    a = ap.parse_args()

    P1 = window_cloud(a.pcap1, a.port1, a.t0, a.seconds)
    P2 = window_cloud(a.pcap2, a.port2, a.t0, a.seconds)
    print(f"LiDAR 1: {len(P1)} points, LiDAR 2: {len(P2)} points (window {a.t0:.1f} to {a.t0 + a.seconds:.1f} s)")
    rows = pair_scores(P1, P2, a.radius, a.with_mirror)
    print(f"\nshare of LiDAR 2 points (5 to 30 m, above the ground) that land within {a.radius} m of LiDAR 1 points,")
    print("after moving LiDAR 2 by the January extrinsic, for each candidate frame mapping:")
    print(f"  {'yaw':>4} {'mirror':>7} {'best variant':>26} {'within radius':>14} {'median NN (m)':>14}")
    for yaw, mir, var, frac, med in rows:
        print(f"  {yaw:4d} {str(mir):>7} {var:>26} {frac*100:13.1f}% {med:14.2f}")
    good = sorted([r for r in rows if np.isfinite(r[3])], key=lambda r: -r[3])
    if len(good) >= 2:
        print(f"\nbest: yaw {good[0][0]}{' mirror' if good[0][1] else ''} and its 180 degree partner "
              f"({good[0][3]*100:.1f}%); next different row {good[2][3]*100:.1f}%" if len(good) > 2 else "")
    print("A mapping and the same mapping turned by 180 degrees give the same score (they swap the transform direction).")
    print("So the winner is a PAIR. The 'best variant' column says which transform direction each member needs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
