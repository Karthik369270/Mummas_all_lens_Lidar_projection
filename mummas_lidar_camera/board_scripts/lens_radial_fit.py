"""
Fit a radial correction to a (scaled) omnidirectional lens file, per lens, from the
board markers, and check it against the fisheye image circle.

Why: the scaled lens files fit the LiDAR near the image centre but push points
outward towards the edge (seen on lenses 2, 5, 6 in the 21 July street clip, and on
the board at 40-50 deg off axis). In the Mei model the radius grows like
tan(theta/2) for xi near 1, faster than a real ~200 deg fisheye.

Model: the scaled file unchanged, except the Mei normalised point m is multiplied by
    s(theta) = 1 + a theta^2 + b theta^4          (theta = angle off the optical axis, rad)
before the file's own (tangential) distortion and K. s(0) = 1, so the centre stays as
the LiDAR checked it. a, b = 0 is the scaled file.

Data: solve_markers_pnp.py caches (marker centres detected in the rectified pinhole
image + LiDAR marker centres). Each detected rectified pixel is mapped back to the raw
fisheye pixel through the exact rectification (scaled file, identity rotation), so the
residual is measured in raw fisheye pixels (2880 x 3840 portrait). Camera position is
fixed (--cam-pos); the rotation and a (and b) are fitted.

Check: the radius of the image circle (where the black border starts) measured on a
raw image of that lens; the fitted model's angle at that radius should be near the
lens's half field of view (about 100 deg for the Insta360 Pro 2's ~200 deg lenses).
That angle is printed, not used in the fit.
"""
import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np


def load_lens(path):
    J = json.loads(Path(path).read_text())
    return np.array(J["K"], float), np.array(J["D"], float).ravel(), float(J["xi"])


def mei(P, K, D, xi, a=0.0, b=0.0, c=1.0):
    """Project camera-frame points with the Mei model, the radial factor s(theta) applied to m."""
    P = np.asarray(P, float)
    N = np.linalg.norm(P, axis=1)
    th = np.arccos(np.clip(P[:, 2] / N, -1, 1))
    den = P[:, 2] + xi * N
    x, y = P[:, 0] / den, P[:, 1] / den
    s = c * (1.0 + a * th ** 2 + b * th ** 4)
    x, y = x * s, y * s
    k1, k2, p1, p2 = D[:4]
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    return np.c_[u, v], np.degrees(th)


def circle_radius(jpg, K, rotate_ccw=True, thr=25):
    import cv2
    img = cv2.imread(str(jpg), cv2.IMREAD_GRAYSCALE)
    if img.shape[1] > img.shape[0] and rotate_ccw:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    img = cv2.GaussianBlur(img, (9, 9), 0)
    cx, cy = K[0, 2], K[1, 2]
    rs = np.arange(1500, 2700)
    out = []
    for ang in np.radians(np.arange(0, 360, 2)):
        us = np.rint(cx + rs * math.cos(ang)).astype(int)
        vs = np.rint(cy + rs * math.sin(ang)).astype(int)
        ok = (us >= 0) & (us < img.shape[1]) & (vs >= 0) & (vs < img.shape[0])
        n_in = int(np.argmin(ok)) if not ok.all() else len(rs)     # in-frame stretch from r = 1500
        if n_in < 50:
            continue
        prof = img[vs[:n_in], us[:n_in]].astype(float)
        isd = prof < thr
        run = np.convolve(isd.astype(int), np.ones(25, int), "valid") == 25   # 25 px of border in a row
        dark = np.flatnonzero(run)
        if len(dark) and dark[0] > 5:      # the dark border starts inside the frame in this direction
            out.append(rs[dark[0]])
    return (float(np.median(out)), len(out)) if out else (float("nan"), 0)


def angle_at_radius(r_px, K, D, xi, a, b, c=1.0):
    """Off-axis angle whose projection lies r_px from the principal point (median over directions)."""
    ths = np.radians(np.linspace(1, 130, 2600))
    res = []
    for phi in np.radians(np.arange(0, 360, 30)):
        P = np.c_[np.sin(ths) * math.cos(phi), np.sin(ths) * math.sin(phi), np.cos(ths)]
        uv, _ = mei(P, K, D, xi, a, b, c)
        r = np.hypot(uv[:, 0] - K[0, 2], uv[:, 1] - K[1, 2])
        mono = np.all(np.diff(r) > 0)
        i = np.searchsorted(r, r_px) if mono else np.argmax(r >= r_px)
        res.append(np.degrees(ths[min(i, len(ths) - 1)]) if r.max() >= r_px else np.nan)
    return float(np.nanmedian(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--omni", required=True, help="the scaled lens file used to rectify --cache's images")
    ap.add_argument("--fx", type=float, required=True, help="rectified pinhole fx = fy of the data folder")
    ap.add_argument("--cx", type=float, default=1440.0)
    ap.add_argument("--cy", type=float, default=1920.0)
    ap.add_argument("--cam-pos", required=True)
    ap.add_argument("--use", default=None, help="extrinsic JSON whose captures_used selects the captures")
    ap.add_argument("--drop", default="", help="comma-separated capture ids to leave out (LiDAR locked onto another object)")
    ap.add_argument("--fix-a", type=float, default=None, help="also fit with a fixed at this value and a free focal scale")
    ap.add_argument("--dark", type=float, default=25, help="grey level below which the image circle's border starts")
    ap.add_argument("--jpg", default=None, help="a raw fisheye image of this lens for the image-circle check")
    ap.add_argument("--out", required=True, help="JSON with the fitted a, b and the refitted extrinsic")
    a_ = ap.parse_args()
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot

    K, D, xi = load_lens(a_.omni)
    Kp = np.array([[a_.fx, 0, a_.cx], [0, a_.fx, a_.cy], [0, 0, 1.0]])
    C = np.array([float(v) for v in a_.cam_pos.split(",")])
    caps = pickle.loads(Path(a_.cache).read_bytes())
    if a_.use:
        used = set(json.loads(Path(a_.use).read_text())["captures_used"])
        caps = [c for c in caps if c["id"] in used]
    drop = set(x for x in a_.drop.split(",") if x)
    caps = [c for c in caps if c["id"] not in drop]
    print(f"{len(caps)} captures ({len(drop)} dropped by --drop)")
    X = np.vstack([c["X"] for c in caps])
    rays = np.c_[np.vstack([c["x"] for c in caps]), np.ones(len(X))] @ np.linalg.inv(Kp).T
    obs, th_obs = mei(rays, K, D, xi)                       # observed marker centres in raw fisheye pixels
    cap_of = np.concatenate([[i] * len(c["X"]) for i, c in enumerate(caps)])
    d_of = np.array([caps[i]["d"] for i in cap_of])

    # mei() must agree with OpenCV for a = b = 0
    import cv2
    cvuv, _ = cv2.omnidir.projectPoints(rays.reshape(1, -1, 3), np.zeros(3), np.zeros(3), K, xi, D.reshape(1, 4))
    print(f"check against cv2.omnidir.projectPoints: max difference {np.abs(cvuv.reshape(-1, 2) - obs).max():.2e} px")

    def unpack(p, nr):
        R = Rot.from_rotvec(p[:3]).as_matrix()
        if nr == "c":                      # a fixed by --fix-a, focal scale c free
            return R, a_.fix_a, 0.0, p[3]
        a = p[3] if nr >= 1 else 0.0
        b = p[4] if nr >= 2 else 0.0
        return R, a, b, 1.0

    def pred(p, nr):
        R, a, b, c = unpack(p, nr)
        uv, th = mei(X @ R.T - R @ C, K, D, xi, a, b, c)
        return uv, th

    # start the rotation from the rays directly (Kabsch on directions)
    Y = X - C
    Y /= np.linalg.norm(Y, axis=1)[:, None]
    Z = rays / np.linalg.norm(rays, axis=1)[:, None]
    H = Y.T @ Z
    U, _, Vt = np.linalg.svd(H)
    R0 = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
    rv0 = Rot.from_matrix(R0).as_rotvec()

    results = {}
    models = [(0, "scaled file (a=b=0)"), (1, "a fitted"), (2, "a, b fitted")]
    if a_.fix_a is not None:
        models.append(("c", f"a fixed at {a_.fix_a}, focal scale c fitted"))
    for nr, name in models:
        p0 = np.r_[rv0, [1.0]] if nr == "c" else np.r_[rv0, np.zeros(nr)]
        fun = lambda p: (pred(p, nr)[0] - obs).ravel()
        sol = least_squares(fun, p0, loss="soft_l1", f_scale=5.0)
        uv, th = pred(sol.x, nr)
        e = np.hypot(*(uv - obs).T)
        R, a, b, c = unpack(sol.x, nr)
        rv0 = sol.x[:3]
        # per capture rms in fisheye pixels
        per = np.array([np.sqrt(np.mean(e[cap_of == i] ** 2)) for i in range(len(caps))])
        thc = np.array([th_obs[cap_of == i].mean() for i in range(len(caps))])
        bins = [(0, 25), (25, 35), (35, 45), (45, 60)]
        bt = "  ".join(f"{lo}-{hi} deg: {np.median(per[(thc >= lo) & (thc < hi)]):5.1f} px (n={int(((thc >= lo) & (thc < hi)).sum())})"
                       if ((thc >= lo) & (thc < hi)).any() else f"{lo}-{hi}: -" for lo, hi in bins)
        axis = R.T @ np.array([0, 0, 1.0])
        print(f"\n{name}: a = {a:+.4f}  b = {b:+.4f}")
        print(f"  marker error median {np.median(per):.1f} px (raw fisheye), by angle off axis: {bt}")
        print(f"  axis azimuth {math.degrees(math.atan2(axis[1], axis[0])):.1f} deg, elevation {math.degrees(math.asin(axis[2])):.1f} deg")
        for deg in (30, 60, 90):
            t_ = math.radians(deg)
            print(f"  s({deg} deg) = {c * (1 + a * t_ ** 2 + b * t_ ** 4):.3f}", end="")
        print()
        results[name] = dict(a=float(a), b=float(b), c=float(c), R=R.tolist(), t=(-R @ C).tolist(),
                             median_px=float(np.median(per)), per_capture_px=per.tolist(),
                             capture_angle_deg=thc.tolist())

    if a_.jpg:
        r_edge, n = circle_radius(a_.jpg, K, thr=a_.dark)
        print(f"\nimage circle: radius {r_edge:.0f} px from the principal point ({n} directions)")
        for name, r in results.items():
            print(f"  angle at the circle edge, {name}: {angle_at_radius(r_edge, K, D, xi, r['a'], r['b'], r['c']):.1f} deg")
        print("  (the Insta360 Pro 2 lenses cover about 200 deg, so about 100 deg is expected)")
        results["image_circle_radius_px"] = r_edge

    results["captures"] = [c["id"] for c in caps]
    results["cam_pos"] = C.tolist()
    results["omni"] = str(a_.omni)
    Path(a_.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {a_.out}")


if __name__ == "__main__":
    main()
