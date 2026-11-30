"""
Refine a lens's rotation about its own vertical axis (the horizontal, yaw-like error) by
lining LiDAR depth edges up with image edges on a street clip. Same idea as
edge_alignment.py (static captures), done here on video with the omni lens model.

What it does
  1. Decodes the LiDAR 1 pcap with project_video.py's own reader (unchanged, imported).
  2. For each chosen video time t it takes the revolution at LiDAR time t + lag and finds
     vertical silhouettes: in each ring, range jumps of more than --jump m between
     neighbouring returns, kept only where the jump continues through at least
     --min-rings rings at the same azimuth (pillars, poles, building corners, the sides of
     parked vehicles; foliage is scattered across rings and drops out). Only the near side
     of each jump, between --rmin and --rmax, is kept.
  3. Projects those points into the raw fisheye frame (lens model as in lens_radial_fit.py)
     with the extrinsic turned by a small angle d about the camera's vertical (y) axis, and
     scores d by the horizontal image gradient under the points (blurred image).
  4. Adds the score profiles of all frames; the best d is the yaw correction. Only points
     within --max-theta of the optical axis are used.

It measures only the horizontal (yaw-like) error. Vertical silhouettes say nothing about
pitch. The vehicle moves, so the lag matters for near edges (use --rmin 8 or more).

Check it first on lenses whose extrinsic is already validated (the best d should be near 0).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lens_radial_fit as lrf  # noqa: E402

VERT_DEG = np.array([-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15], float)


def frames_at(video, times):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    want = {int(round(t * fps)): t for t in times}
    out, i, last = {}, 0, max(want)
    while i <= last and cap.grab():
        if i in want:
            ok, fr = cap.retrieve()
            if fr.shape[1] > fr.shape[0]:
                fr = cv2.rotate(fr, cv2.ROTATE_90_COUNTERCLOCKWISE)
            out[want[i]] = fr
        i += 1
    cap.release()
    return out


def silhouettes(P, jump, min_rings, rmin, rmax):
    r = np.linalg.norm(P, axis=1)
    el = np.degrees(np.arctan2(P[:, 2], np.hypot(P[:, 0], P[:, 1])))
    ring = np.argmin(np.abs(el[:, None] - np.sort(VERT_DEG)[None, :]), axis=1)
    az = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    cand = []          # (az, ring, side, index of near point)
    for k in range(16):
        idx = np.flatnonzero(ring == k)
        if len(idx) < 50:
            continue
        idx = idx[np.argsort(az[idx])]
        rr = r[idx]
        d = np.diff(rr)
        for j in np.flatnonzero(np.abs(d) > jump):
            near = idx[j] if d[j] > 0 else idx[j + 1]
            side = 1 if d[j] > 0 else -1          # near side is at lower (+1) or higher (-1) azimuth
            if rmin <= r[near] <= rmax:
                cand.append((az[near], k, side, near))
    if not cand:
        return np.zeros(0, int)
    C = np.array(cand)
    keep = []
    for s in (1, -1):
        Cs = C[C[:, 2] == s]
        order = np.argsort(Cs[:, 0])
        Cs = Cs[order]
        for i in range(len(Cs)):
            m = np.abs(Cs[:, 0] - Cs[i, 0]) < 0.5
            if len(np.unique(Cs[m, 1])) >= min_rings:
                keep.append(int(Cs[i, 3]))
    return np.unique(np.array(keep, int))


def roty(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv-dir", required=True, help="folder with project_video.py")
    ap.add_argument("--pcap", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--extrinsic", required=True, help="JSON with R, t and a 'lens' block (omni, radial_a, focal_scale_c)")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--lag", type=float, default=0.5)
    ap.add_argument("--times", default="2:22:0.5", help="start:stop:step video seconds")
    ap.add_argument("--jump", type=float, default=0.8)
    ap.add_argument("--min-rings", type=int, default=4)
    ap.add_argument("--rmin", type=float, default=8.0)
    ap.add_argument("--rmax", type=float, default=40.0)
    ap.add_argument("--max-theta", type=float, default=60.0)
    ap.add_argument("--search", type=float, default=8.0, help="+- degrees")
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--blur", type=float, default=3.0, help="Gaussian sigma in pixels of the 2880-wide frame")
    ap.add_argument("--out", default=None, help="write the corrected extrinsic here")
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.pv_dir)
    import project_video as pv

    E = json.loads(Path(a.extrinsic).read_text())
    R0, t0v = np.array(E["R"]), np.array(E["t"])
    L = E["lens"]
    omni = Path(L["omni"])
    if not omni.is_absolute():
        omni = Path(a.repo) / omni
    K, D, xi = lrf.load_lens(omni)
    la, lb, lc = L.get("radial_a", 0.0), L.get("radial_b", 0.0), L.get("focal_scale_c", 1.0)

    pk = pv.read_packets(a.pcap)
    revs = pv.decode(pk, pk[0][0])
    s0, s1, st = (float(x) for x in a.times.split(":"))
    times = list(np.round(np.arange(s0, s1 + 1e-9, st), 3))
    frames = frames_at(a.video, times)
    deltas = np.arange(-a.search, a.search + 1e-9, a.step)
    total = np.zeros(len(deltas))
    used = 0
    for t in times:
        if t not in frames:
            continue
        i, dt = pv.pick_rev(revs, t + a.lag)
        if abs(dt) > 0.06:
            continue
        P = revs[i]["P"].astype(float)
        sel = silhouettes(P, a.jump, a.min_rings, a.rmin, a.rmax)
        if len(sel) < 20:
            continue
        g = cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), a.blur)
        gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
        h, w = gx.shape
        Pc0 = P[sel] @ R0.T + t0v
        prof = np.zeros(len(deltas))
        n_in = 0
        for k, dd in enumerate(deltas):
            Pc = Pc0 @ roty(dd).T
            uv, th = lrf.mei(Pc, K, D, xi, la, lb, lc)
            ok = (th < a.max_theta) & (uv[:, 0] >= 1) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < h - 1)
            if k == len(deltas) // 2:
                n_in = int(ok.sum())
            if ok.sum() == 0:
                continue
            prof[k] = gx[uv[ok, 1].astype(int), uv[ok, 0].astype(int)].mean()
        if n_in < 20:
            continue
        prof /= max(prof.mean(), 1e-6)      # each frame weighs the same
        total += prof
        used += 1
        print(f"  t {t:5.2f} s: {n_in:4d} edge points, best {deltas[np.argmax(prof)]:+.1f} deg (contrast {prof.max() / prof.mean():.2f})")
    if used == 0:
        raise SystemExit("no usable frames")
    best = float(deltas[np.argmax(total)])
    contrast = float(total.max() / total.mean())
    # spread: half-width of the peak at 90% of its height above the mean
    lvl = total.mean() + 0.9 * (total.max() - total.mean())
    above = deltas[total >= lvl]
    print(f"\n{used} frames. Best yaw correction {best:+.2f} deg about the camera's vertical axis "
          f"(peak {above.min():+.1f} to {above.max():+.1f} deg at 90%), contrast {contrast:.2f}")
    print("  contrast near 1.0: no clear answer; above about 1.15 with one peak: usable")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7, 3.5))
        plt.plot(deltas, total / used)
        plt.axvline(best, color="r", ls="--")
        plt.xlabel("yaw correction about the camera's vertical axis (deg)")
        plt.ylabel("mean edge score")
        plt.title(Path(a.extrinsic).name)
        plt.tight_layout()
        plt.savefig(a.plot, dpi=120)
    if a.out:
        Rn = roty(best) @ R0
        C = -R0.T @ t0v
        out = dict(E)
        out.update(R=Rn.tolist(), t=(-Rn @ C).tolist(),
                   edge_alignment=dict(yaw_correction_deg=best, contrast=contrast, frames=used, lag=a.lag,
                                       rmin=a.rmin, rmax=a.rmax, max_theta=a.max_theta, video=str(a.video),
                                       from_extrinsic=str(a.extrinsic)))
        Path(a.out).write_text(json.dumps(out, indent=2))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
