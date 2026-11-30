"""Lens model and calibration files.

Lens model: the Mei / omnidirectional model of the scaled lens file, with the normalised point multiplied by
c * (1 + a theta^2 + b theta^4) (theta = angle off the optical axis, rad). a = b = 0, c = 1 is the plain scaled
file (cv2.omnidir). Frames: raw fisheye images turned upright to portrait 2880 x 3840 (stored landscape frames
are rotated 90 deg counter-clockwise). Extrinsic convention: p_cam = R @ p_lidar + t (camera: OpenCV axes).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import cv2
import numpy as np

PKG = Path(__file__).resolve().parent
DEFAULT_CALIB = PKG.parent / "calibration"
VARIANTS = ("yawfix", "fisheye", "rectified")


def mei(P, K, D, xi, a=0.0, b=0.0, c=1.0):
    """Project camera-frame points. Returns u, v (pixels of the upright 2880 x 3840 frame) and theta (deg)."""
    P = np.asarray(P, float)
    N = np.linalg.norm(P, axis=1)
    th = np.arccos(np.clip(P[:, 2] / np.maximum(N, 1e-12), -1, 1))
    den = P[:, 2] + xi * N
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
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
    return u, v, np.degrees(th)


def _first(pattern):
    g = sorted(glob.glob(str(pattern)))
    return Path(g[0]) if g else None


def load_lens(n, calib_dir=None, variant="yawfix", extrinsic=None, omni=None):
    """Lens n's model and LiDAR 1 extrinsic from the calibration folder (calibration/lensN/).

    variant: 'yawfix'  -> extrinsic_L1_lensN_fisheye_yawfix.json (street-corrected yaw), else fisheye
             'fisheye' -> extrinsic_L1_lensN_fisheye.json (board solve + edge term), else rectified
             'rectified' -> extrinsic_L1_lensN_rectified.json with the plain scaled file (a = 0)
    extrinsic / omni: explicit files (override the folder).
    """
    d = Path(calib_dir or DEFAULT_CALIB) / f"lens{n}"
    if extrinsic is None:
        order = {"yawfix": ["_fisheye_yawfix", "_fisheye", "_rectified"],
                 "fisheye": ["_fisheye", "_rectified"],
                 "rectified": ["_rectified"]}[variant]
        for suf in order:
            p = d / f"extrinsic_L1_lens{n}{suf}.json"
            if p.exists():
                extrinsic = p
                break
        if extrinsic is None:
            raise SystemExit(f"no extrinsic for lens {n} in {d}")
    extrinsic = Path(extrinsic)
    E = json.loads(extrinsic.read_text())
    Lb = E.get("lens", {}) if "rectified" not in extrinsic.name else {}
    if omni is None and Lb.get("omni") and (extrinsic.parent / Path(Lb["omni"]).name).exists():
        omni = extrinsic.parent / Path(Lb["omni"]).name          # lens file saved beside the extrinsic
    if omni is None:
        omni = _first(extrinsic.parent / f"lens{n}_scaled_*omni.json") or _first(d / f"lens{n}_scaled_*omni.json")
    if omni is None or not Path(omni).exists():
        raise SystemExit(f"no lens file for lens {n} (looked in {d})")
    J = json.loads(Path(omni).read_text())
    R, t = np.array(E["R"], float), np.array(E["t"], float)
    return dict(n=n, K=np.array(J["K"], float), D=np.array(J["D"], float).ravel(), xi=float(J["xi"]),
                a=float(Lb.get("radial_a", 0.0)), b=float(Lb.get("radial_b", 0.0)), c=float(Lb.get("focal_scale_c", 1.0)),
                R=R, t=t, C=-R.T @ t, omni=str(omni), extrinsic=str(extrinsic))


def project(L, P, max_theta=95.0, w=2880, h=3840):
    """LiDAR points -> (u, v, range from the lens, mask of kept points) in the upright raw frame of lens L."""
    Pc = np.asarray(P, float) @ L["R"].T + L["t"]
    u, v, th = mei(Pc, L["K"], L["D"], L["xi"], L["a"], L["b"], L["c"])
    r = np.linalg.norm(Pc, axis=1)
    ok = (th < max_theta) & np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u[ok], v[ok], r[ok], ok


def upright(frame):
    """Stored 3840 x 2880 landscape frames -> upright portrait (90 deg counter-clockwise)."""
    return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE) if frame.shape[1] > frame.shape[0] else frame


def draw_points(img, u, v, rng, max_range=40.0, radius=1, wrap=False):
    """Range-coloured dots (turbo: blue near, red far); far points drawn first."""
    if len(u) == 0:
        return 0
    H, W = img.shape[:2]
    col = cv2.applyColorMap((np.clip(rng / max_range, 0, 1) * 255).astype(np.uint8).reshape(-1, 1),
                            cv2.COLORMAP_TURBO).reshape(-1, 3)
    order = np.argsort(-rng)
    ui = np.round(u[order]).astype(int)
    vi = np.round(v[order]).astype(int)
    col = col[order]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            uu, vv = ui + dx, vi + dy
            if wrap:
                uu = uu % W
                m = (vv >= 0) & (vv < H)
            else:
                m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            img[vv[m], uu[m]] = col[m]
    return len(ui)


def label(img, lines, scale=None):
    s = scale or max(0.6, img.shape[1] / 3500)
    for k, text in enumerate(lines):
        y = int(40 * s * 1.25) * (k + 1)
        cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), max(3, int(5 * s)), cv2.LINE_AA)
        cv2.putText(img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
