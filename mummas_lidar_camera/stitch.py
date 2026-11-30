"""Calibrated six-lens equirectangular stitcher.

The panorama is a spherical camera at the camera body O with axes tied to LiDAR 1:
image centre = LiDAR +x (forward), left half = +y (left), top = +z (up). Every pixel is a ray from O; the scene
point O + radius * ray is projected into each raw fisheye frame with that lens's own model and extrinsic, and the
lenses are blended with weights exp(-(theta_n - theta_min) / tau) (each pixel comes mostly from the lens whose axis
is closest). Because the geometry is fixed by the calibration, one extrinsic maps LiDAR 1 onto every panorama:
    p = R_PANO @ (p_lidar - O);  lon = atan2(p_x, p_z);  lat = asin(-p_y / |p|)
    u = (lon / 2 pi + 0.5) * W;  v = (0.5 - lat / pi) * H
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import lens as lensmod
from .lidar import VERT_DEG

O_BODY_DEFAULT = np.array([0.035, 0.461, 0.225])     # camera body in the LiDAR 1 frame (photo measurement)
R_PANO = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


def body_centre(calib_dir=None):
    p = Path(calib_dir or lensmod.DEFAULT_CALIB) / "stitched_equirect" / "extrinsic_L1_stitched_equirect.json"
    if p.exists():
        return np.array(json.loads(p.read_text())["camera_position_in_lidar"], float)
    return O_BODY_DEFAULT.copy()


def Rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def apply_yaw(L, deg):
    """Turn lens L about the LiDAR vertical through its own centre; + moves its content to the right."""
    if deg:
        L = dict(L)
        L["R"] = L["R"] @ Rz(-deg)
        L["t"] = -L["R"] @ L["C"]
    return L


def pano_rays(W, H):
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    lon, lat = np.meshgrid((u - 0.5) * 2 * np.pi, (0.5 - v) * np.pi)
    Pp = np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1).reshape(-1, 3)
    return Pp @ R_PANO                      # pano camera frame -> LiDAR frame directions


def lidar_to_pano(P, W, H, O):
    Q = (np.asarray(P, float) - O) @ R_PANO.T
    r = np.linalg.norm(Q, axis=1)
    lon = np.arctan2(Q[:, 0], Q[:, 2])
    lat = np.arcsin(np.clip(-Q[:, 1] / np.maximum(r, 1e-9), -1, 1))
    return (lon / (2 * np.pi) + 0.5) * W, (0.5 - lat / np.pi) * H, r


def extrinsic_dict(W, H, O, lenses, radius, tau, offsets, note=""):
    return dict(
        R=R_PANO.tolist(), t=(-R_PANO @ O).tolist(), camera_position_in_lidar=O.tolist(),
        model="equirectangular spherical camera", image_size=dict(w=W, h=H),
        projection=("p = R @ p_lidar + t;  lon = atan2(p_x, p_z);  lat = asin(-p_y / |p|);  "
                    "u = (lon / (2 pi) + 0.5) * w;  v = (0.5 - lat / pi) * h"),
        axes="pano camera: z = LiDAR x (forward, image centre), x = -LiDAR y (right), y = -LiDAR z (down)",
        stitch=dict(radius_m=radius, tau_deg=tau, offsets_frames=list(offsets),
                    lenses={L["n"]: dict(extrinsic=L["extrinsic"], omni=L["omni"], radial_a=L["a"],
                                         focal_scale_c=L["c"], R_used=L["R"].tolist(), t_used=L["t"].tolist())
                            for L in lenses}),
        note=("Valid for panoramas made by mummas-project stitched with these lens files and extrinsics. "
              "Not valid for Insta360's own stitched video. " + note),
    )


class Stitcher:
    def __init__(self, lenses, O, W=3840, H=1920, radius=10.0, tau=1.5, max_theta=96.0, valid_masks=None):
        self.W, self.H, self.O, self.lenses = W, H, O, lenses
        X = O[None, :] + radius * pano_rays(W, H)
        thetas, self.maps = [], []
        for k, L in enumerate(lenses):
            Pc = X @ L["R"].T + L["t"]
            u, v, th = lensmod.mei(Pc, L["K"], L["D"], L["xi"], L["a"], L["b"], L["c"])
            ok = (th < max_theta) & (u >= 0) & (u < 2879) & (v >= 0) & (v < 3839)
            if valid_masks is not None:
                m = valid_masks[k]
                ok &= m[np.clip(v.astype(int), 0, 3839), np.clip(u.astype(int), 0, 2879)] > 0
            thetas.append(np.where(ok, th, 1e3))
            mx = np.where(ok, u, -1).reshape(H, W).astype(np.float32)
            my = np.where(ok, v, -1).reshape(H, W).astype(np.float32)
            self.maps.append(cv2.convertMaps(mx, my, cv2.CV_16SC2))
        T = np.stack(thetas)
        tmin = T.min(0)
        Wt = np.exp(-(T - tmin[None]) / tau)
        Wt[T > 500] = 0
        Wt /= np.maximum(Wt.sum(0, keepdims=True), 1e-9)
        self.owner = np.argmin(T, 0).reshape(H, W)
        self.theta_min = tmin.reshape(H, W)
        self.wts = [Wt[k].reshape(H, W).astype(np.float32) for k in range(len(lenses))]
        hole = (tmin > 500).reshape(H, W)            # small cap at the zenith no lens covers: copy nearest row
        self.fill_map = None
        if hole.any():
            fy = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
            fx = np.tile(np.arange(W, dtype=np.float32)[None, :], (H, 1))
            for c in np.flatnonzero(hole.any(0)):
                good = np.flatnonzero(~hole[:, c])
                if len(good):
                    bad = np.flatnonzero(hole[:, c])
                    fy[bad, c] = good[np.argmin(np.abs(good[None, :] - bad[:, None]), axis=1)]
            self.fill_map = (fx, fy)

    def stitch(self, frames):
        acc = np.zeros((self.H, self.W, 3), np.float32)
        for k, fr in enumerate(frames):
            w = self.wts[k]
            warped = cv2.remap(fr, *self.maps[k], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            cv2.accumulateProduct(warped.astype(np.float32), cv2.merge([w, w, w]), acc)
        out = np.clip(acc, 0, 255).astype(np.uint8)
        if self.fill_map is not None:
            out = cv2.remap(out, self.fill_map[0], self.fill_map[1], cv2.INTER_NEAREST)
        return out


def find_lens_videos(run_dir):
    """Video of each lens 1..6 in a run folder (LENSn/video_lensn.mp4, or lensn.mp4 as in the clip folders)."""
    run = Path(run_dir)
    out = []
    for n in range(1, 7):
        for p in (run / f"LENS{n}" / f"video_lens{n}.mp4", run / f"lens{n}.mp4", run / f"LENS{n}.mp4",
                  run / f"video_lens{n}.mp4"):
            if p.exists():
                out.append(p)
                break
        else:
            raise SystemExit(f"no video for lens {n} in {run}")
    return out


class LensVideos:
    """Six readers; frame f of lens 1 is paired with frame f + offsets[n-1] of lens n."""

    def __init__(self, paths, offsets=(0, 0, 0, 0, 0, 0)):
        self.caps = [cv2.VideoCapture(str(p)) for p in paths]
        self.fps = self.caps[0].get(cv2.CAP_PROP_FPS)
        self.nf = [int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in self.caps]
        self.offsets = list(offsets)

    def seek(self, f1):
        for k, c in enumerate(self.caps):
            c.set(cv2.CAP_PROP_POS_FRAMES, max(0, f1 + self.offsets[k]))

    def read(self):
        out = []
        for c in self.caps:
            ok, fr = c.read()
            if not ok:
                return None
            out.append(lensmod.upright(fr))
        return out

    def at(self, t):
        self.seek(int(round(t * self.fps)))
        return self.read()


def image_circle_masks(paths, t_list=(5.0, 20.0, 35.0, 50.0)):
    """Per lens: pixels inside the bright fisheye image circle (black border excluded)."""
    masks = []
    for p in paths:
        c = cv2.VideoCapture(str(p))
        fps, nf = c.get(cv2.CAP_PROP_FPS), c.get(cv2.CAP_PROP_FRAME_COUNT)
        mx = None
        for t in t_list:
            f = min(int(t * fps), int(nf) - 2)
            c.set(cv2.CAP_PROP_POS_FRAMES, max(0, f))
            ok, fr = c.read()
            if not ok:
                continue
            g = cv2.cvtColor(lensmod.upright(fr), cv2.COLOR_BGR2GRAY)
            mx = g if mx is None else np.maximum(mx, g)
        if mx is None:
            raise SystemExit(f"could not read frames from {p}")
        m = (cv2.GaussianBlur(mx, (0, 0), 3) > 30).astype(np.uint8)
        _, lab, st, _ = cv2.connectedComponentsWithStats(m)
        m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
        masks.append(cv2.erode(m, np.ones((25, 25), np.uint8)))
    return masks


def blind_zone_mask(revs, W, H, O, n_revs=100, min_frac=0.2, r_draw=10.0):
    """Directions LiDAR 1 cannot see past the vehicle: (ring, 0.5 deg) cells with a return beyond 2.5 m in fewer
    than min_frac of n_revs revolutions spread over the recording, drawn as seen from O at r_draw metres."""
    idx = np.linspace(min(20, len(revs) - 1), max(0, len(revs) - 20), n_revs).astype(int)
    far = np.zeros((16, 720))
    for i in idx:
        P = revs[i]["P"].astype(float)
        r = np.linalg.norm(P, axis=1)
        el = np.degrees(np.arctan2(P[:, 2], np.hypot(P[:, 0], P[:, 1])))
        ring = np.argmin(np.abs(el[:, None] - VERT_DEG[None]), 1)
        b = (((np.degrees(np.arctan2(P[:, 1], P[:, 0])) + 360) % 360) * 2).astype(int) % 720
        g = np.zeros((16, 720))
        g[ring[r > 2.5], b[r > 2.5]] = 1
        far += g
    blocked = (far / len(idx)) < min_frac
    mask = np.zeros((H, W), np.uint8)
    for k, bb in zip(*np.nonzero(blocked)):
        pts = []
        for daz, de in ((0, -1), (0.5, -1), (0.5, 1), (0, 1)):
            az, el = math.radians(bb / 2 + daz), math.radians(VERT_DEG[k] + de)
            X = r_draw * np.array([[math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]])
            u, v, _ = lidar_to_pano(X, W, H, O)
            pts.append((u[0], v[0]))
        pts = np.array(pts)
        if pts[:, 0].max() - pts[:, 0].min() > W / 2:
            pts[pts[:, 0] < W / 2, 0] += W
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
        if pts[:, 0].max() >= W:
            q = pts.copy()
            q[:, 0] -= W
            cv2.fillPoly(mask, [np.round(q).astype(np.int32)], 1)
    return mask.astype(bool), blocked


def shade(img, mask):
    if mask is None or not mask.any():
        return
    H, W = mask.shape
    hatch = ((np.add.outer(np.arange(H), np.arange(W)) // 6) % 4 == 0)
    img[mask] = (0.6 * img[mask].astype(np.float32) + 0.4 * 90).astype(np.uint8)
    img[mask & hatch] = (60, 60, 60)
