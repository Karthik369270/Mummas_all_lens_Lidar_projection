#!/usr/bin/env python3
"""
calibrate_board.py

LiDAR-to-camera extrinsic from the calibration board, using the algorithm of
ankitdhall/lidar_camera_calibration without ROS or a GUI.

What that package does, read from its source (Find_RT.h, Corners.cpp):

    camera side   one ArUco pose -> the four board corners, placed from the
                  board dimensions
    lidar side    the user clicks a polygon round each board edge, a line is
                  RANSAC-fitted through the points in each, and the four line
                  intersections are the corners
    solve         SVD (Kabsch) between the two sets of four corners

This keeps the solve and replaces the two inputs with automatic ones:

  camera   PnP on all four markers' centres. The package uses one 0.2 m
           marker; four markers 1.1 x 0.7 m apart fix the pose far better.

  lidar    plane fit on the board cluster, then a rectangle of the KNOWN size
           (1.4 x 1.0 m, from the drawing) fitted to the per-ring chords.
           With 16 rings about 19 cm apart at 5.5 m the top and bottom edges
           are never sampled, so they cannot be line-fitted. What the rings do
           tell you is which rings hit the board and which did not, and that
           bounds the vertical position. The posterior mean over everything
           consistent with that is used, and its spread is reported.

Corners from every capture are pooled into one solve, with outlier captures
rejected and a bootstrap over captures for the uncertainty.

Frames
    LiDAR   x forward, y left, z up (as in the txt clouds)
    camera  OpenCV: x right, y down, z forward, of the RECTIFIED PINHOLE image
            in the data folder - not the raw fisheye lens
    board   x right, y up, z toward the viewer, origin at the plate centre

Usage
    python calibrate_board.py --data data_sep22_fov120 --debug-dir cal_debug
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# board model - engineering drawing, millimetres converted to metres
# --------------------------------------------------------------------------
BOARD_W, BOARD_H = 1.400, 1.000
# marker centres, board frame (x right, y up): TL, TR, BL, BR
MARKER_XY = np.array([[-0.55, 0.35], [0.55, 0.35], [-0.55, -0.35], [0.55, -0.35]])
# plate corners: TL, TR, BR, BL
CORNERS_XY = np.array([[-0.70, 0.50], [0.70, 0.50], [0.70, -0.50], [-0.70, -0.50]])
CORNER_NAMES = ["TL", "TR", "BR", "BL"]

RING_EL = -15.0 + 2.0 * np.arange(16)          # VLP-16 elevations, degrees


def _xyz0(xy):
    return np.c_[xy, np.zeros(len(xy))]


# --------------------------------------------------------------------------
# camera side
# --------------------------------------------------------------------------
def _aruco_detect_default(gray):
    import cv2
    ad = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    try:
        p = cv2.aruco.DetectorParameters()
    except Exception:                                   # OpenCV < 4.7
        p = cv2.aruco.DetectorParameters_create()
    try:
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    except Exception:
        pass
    if hasattr(cv2.aruco, "ArucoDetector"):
        corners, ids, _ = cv2.aruco.ArucoDetector(ad, p).detectMarkers(gray)
    else:                                               # OpenCV < 4.7
        corners, ids, _ = cv2.aruco.detectMarkers(gray, ad, parameters=p)
    return corners, ids


def _aruco_detect(gray):
    """Default detection first. If fewer than 4 markers are found, retry with a relaxed
    size gate and a 2x upscale, for small distant boards (see patch_aruco_detect.py)."""
    import cv2
    corners, ids = _aruco_detect_default(gray)
    if ids is not None and len(ids) >= 4:
        return corners, ids
    ad = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    try:
        p = cv2.aruco.DetectorParameters()
    except Exception:                                   # OpenCV < 4.7
        p = cv2.aruco.DetectorParameters_create()
    for name, val in (("cornerRefinementMethod", cv2.aruco.CORNER_REFINE_SUBPIX),
                      ("minMarkerPerimeterRate", 0.008),
                      ("adaptiveThreshWinSizeMax", 63),
                      ("adaptiveThreshWinSizeStep", 8)):
        try:
            setattr(p, name, val)
        except Exception:
            pass
    best_c, best_i = corners, ids
    for scale in (1.0, 2.0):
        img = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale,
                                                   interpolation=cv2.INTER_CUBIC)
        if hasattr(cv2.aruco, "ArucoDetector"):
            c, i, _ = cv2.aruco.ArucoDetector(ad, p).detectMarkers(img)
        else:                                           # OpenCV < 4.7
            c, i, _ = cv2.aruco.detectMarkers(img, ad, parameters=p)
        if i is not None and (best_i is None or len(i) > len(best_i)):
            best_c, best_i = tuple((x / scale).astype(np.float32) for x in c), i
        if best_i is not None and len(best_i) >= 4:
            break
    return best_c, best_i


def _centre(c):
    """Projective centre of a quad: intersection of its diagonals."""
    p1, p2, p3, p4 = c
    d1, d2 = p3 - p1, p4 - p2
    s = np.linalg.solve(np.array([d1, -d2]).T, p2 - p1)
    return p1 + s[0] * d1


def camera_board_pose(png, K, ids_expected):
    import cv2
    gray = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, "image unreadable"
    corners, ids = _aruco_detect(gray)
    if ids is None or len(ids) == 0:
        return None, "no markers found"
    ids = ids.flatten()
    sel = [i for i, m in enumerate(ids) if int(m) in ids_expected]
    if len(sel) < 4:
        return None, f"only {len(sel)} of the 4 board markers found (ids seen: {sorted(int(x) for x in ids)})"
    sel = sel[:4]
    cen = np.array([_centre(corners[i].reshape(4, 2).astype(float)) for i in sel])

    # label by position in the image: two top, two bottom, left to right
    order = np.argsort(cen[:, 1])
    top, bot = order[:2], order[2:]
    top = top[np.argsort(cen[top, 0])]
    bot = bot[np.argsort(cen[bot, 0])]
    img = cen[[top[0], top[1], bot[0], bot[1]]]            # TL TR BL BR

    tilt = math.degrees(math.atan2(img[1, 1] - img[0, 1], img[1, 0] - img[0, 0]))
    if abs(tilt) > 25:
        return None, f"board rolled {tilt:.0f} deg in the image - labelling by position is not safe"

    obj = _xyz0(MARKER_XY)
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    best = []
    for rv, tv in zip(rvecs, tvecs):
        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
        e = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, axis=1))))
        best.append((e, rv, tv))
    best.sort(key=lambda t: t[0])
    e0, rv, tv = best[0]
    ambiguity = (best[1][0] / max(e0, 1e-6)) if len(best) > 1 else 99.0
    R, _ = cv2.Rodrigues(rv)
    t = tv.reshape(3)
    if np.dot(R[:, 2], -t) <= 0:
        return None, "pose has the board facing away - marker labelling is mirrored"
    cc = (R @ _xyz0(CORNERS_XY).T).T + t
    # Two planar solutions that fit equally well only matter if they are
    # different poses. For a near-frontal board they are almost the same pose,
    # and rejecting on the reprojection ratio throws those captures away.
    alt = None
    if len(best) > 1:
        R2, _ = cv2.Rodrigues(best[1][1])
        t2 = best[1][2].reshape(3)
        cc2 = (R2 @ _xyz0(CORNERS_XY).T).T + t2
        spread = float(np.max(np.linalg.norm(cc - cc2, axis=1)))
        if spread > 0.03 and np.dot(R2[:, 2], -t2) > 0:
            alt = dict(R=R2, t=t2, corners=cc2, reproj=best[1][0], spread=spread)
        if spread > 0.03 and ambiguity < 2.0 and not IPPE_LIDAR:
            return None, (f"planar pose ambiguity: two candidate poses differ by "
                          f"{spread*100:.0f} cm at the corners (reprojection ratio {ambiguity:.1f})")
    return dict(R=R, t=t, corners=cc, reproj=e0, dist=float(np.linalg.norm(t)),
                ambiguity=ambiguity, alt=alt), "ok"


# ---- choosing between the two IPPE poses with the LiDAR plane -------------------
IPPE_LIDAR = False   # set by --ippe-lidar
IPPE_MAX = 20.0      # deg: the chosen pose must agree with the LiDAR within this
IPPE_MARGIN = 10.0   # deg: and be this much closer than the other pose


def _local_normal(n, c, up):
    """Board normal in a frame tied to the sensor's line of sight and its 'up':
    e1 along the ray to the board, e2 = up x e1 (left), e3 = e1 x e2. Needs no
    extrinsic, only that each sensor knows roughly which way is up. The two IPPE
    poses mirror the normal about the ray, so they differ in (e2, e3)."""
    e1 = c / np.linalg.norm(c)
    e2 = np.cross(up, e1)
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return np.array([n @ e1, n @ e2, n @ e3])


def ippe_choose(cam, f):
    """Pick the camera pose whose board normal matches the LiDAR's in the local
    frame. LiDAR up = +z (sensor level). Camera up = -y of the rectified image:
    only approximate (the camera is pitched/rolled a few degrees), hence the margin.
    Returns (cam, message); cam None if the LiDAR cannot decide."""
    nl = _local_normal(f["plane_n"], f["corners"].mean(0), np.array([0.0, 0.0, 1.0]))
    up_c = np.array([0.0, -1.0, 0.0])
    a0 = math.degrees(math.acos(np.clip(_local_normal(cam["R"][:, 2], cam["t"], up_c) @ nl, -1, 1)))
    alt = cam["alt"]
    a1 = math.degrees(math.acos(np.clip(_local_normal(alt["R"][:, 2], alt["t"], up_c) @ nl, -1, 1)))
    tag = f"IPPE poses differ {alt['spread']*100:.0f} cm; normal vs LiDAR {a0:.0f} / {a1:.0f} deg (best-reprojection / other)"
    if min(a0, a1) > IPPE_MAX or abs(a0 - a1) < IPPE_MARGIN:
        if cam["ambiguity"] < 2.0:
            return None, tag + " - LiDAR cannot decide, rejected"
        return cam, tag + " - LiDAR cannot decide, kept best-reprojection pose"
    if a0 <= a1:
        return cam, tag + " - kept best-reprojection pose"
    new = dict(cam, R=alt["R"], t=alt["t"], corners=alt["corners"], reproj=alt["reproj"],
               dist=float(np.linalg.norm(alt["t"])))
    return new, tag + " - SWITCHED to the other pose"


# --------------------------------------------------------------------------
# lidar side
# --------------------------------------------------------------------------
def voxel_clusters(xyz, voxel=0.15, min_points=30):
    keys = np.floor(xyz / voxel).astype(np.int64)
    vm = {}
    for i, k in enumerate(map(tuple, keys)):
        vm.setdefault(k, []).append(i)
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    seen, out = set(), []
    for k in vm:
        if k in seen:
            continue
        stack, mem = [k], []
        seen.add(k)
        while stack:
            v = stack.pop()
            mem.extend(vm[v])
            for o in offs:
                nb = (v[0] + o[0], v[1] + o[1], v[2] + o[2])
                if nb in vm and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(mem) >= min_points:
            out.append(np.array(mem))
    out.sort(key=lambda a: -len(a))
    return out


def fit_plane(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    return c, vt[2]


def ransac_plane(P, rng, iters=800, thr=0.03, max_nz=0.30):
    N = len(P)
    best, best_cnt = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(N, 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if abs(n[2]) > max_nz:
            continue
        inl = np.abs((P - a) @ n) < thr
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best, best_cnt = inl, cnt
    if best is None:
        return None
    c, n = fit_plane(P[best])
    return np.abs((P - c) @ n) < thr


TILT_MAX = 0.0     # deg; set by --tilt-max. 0 = vertical planes only (the original search)


def vertical_plane_candidates(Q, how_many=2, width=0.05, min_pts=30, tilt_max=None):
    """
    Best straight lines in the top-down view, found by scanning every angle and
    counting points within +-width of the line. A vertical plane is a line seen
    from above, and a 1.4 m board is a long one. RANSAC with three random points
    was not good enough: when the three land on a narrow strip (a person, a pole)
    the plane can swing about that strip freely and still fit it, so it picked
    planes yawed off the board.

    With tilt_max > 0 the plane normal is also tilted up/down in 5 deg steps up
    to +-tilt_max, so a board held tilted back or forward is found too. A board
    tilted 30 deg is not a thin line from above (on the lens 5 data its rings
    spread 0.46 m in range), so the vertical-only scan picked the holders' legs.
    """
    tilt_max = TILT_MAX if tilt_max is None else tilt_max
    tilts = np.radians(np.arange(-tilt_max, tilt_max + 0.1, 5.0)) if tilt_max > 0 else np.zeros(1)
    out, rem = [], np.ones(len(Q), bool)
    win = int(round(2 * width / 0.01)) + 1
    for _ in range(how_many):
        idx = np.flatnonzero(rem)
        if len(idx) < min_pts:
            break
        xyz = Q[idx]
        best_cnt, best = 0, None
        for th, ph in ((t, p) for t in np.radians(np.arange(0.0, 180.0, 1.0)) for p in tilts):
            nrm = np.array([math.cos(th) * math.cos(ph), math.sin(th) * math.cos(ph), math.sin(ph)])
            d = xyz @ nrm
            lo = d.min()
            h = np.bincount(((d - lo) / 0.01).astype(int))
            cs = np.concatenate([[0], np.cumsum(h)])
            if len(cs) <= win:
                continue
            cnt = cs[win:] - cs[:-win]
            j = int(np.argmax(cnt))
            if cnt[j] > best_cnt:
                best_cnt, best = int(cnt[j]), (nrm, lo + (j + win / 2.0) * 0.01)
        if best is None or best_cnt < min_pts:
            break
        sel = idx[np.abs(xyz @ best[0] - best[1]) < width]
        out.append(sel)
        rem[sel] = False
    return out


def ring_index(xyz):
    el = np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    return np.clip(np.rint((el + 15.0) / 2.0).astype(int), 0, 15)


def _chord(uc, vc, psi, vk, W, H, sides=False):
    """
    Horizontal chord of a rolled rectangle at height vk; length<=0 if empty.
    With sides=True also says whether each end lies on a vertical side (True)
    or where the ring exits through the top/bottom edge (False).
    """
    c, s = np.cos(psi), np.sin(psi)
    dv = vk - vc
    lo1, hi1 = (-W / 2 - s * dv) / c, (W / 2 - s * dv) / c
    a, b = (c * dv - H / 2) / s, (c * dv + H / 2) / s
    lo = np.maximum(lo1, np.minimum(a, b))
    hi = np.minimum(hi1, np.maximum(a, b))
    if sides:
        return uc + lo, uc + hi, hi - lo, lo1 >= np.minimum(a, b), hi1 <= np.maximum(a, b)
    return uc + lo, uc + hi, hi - lo


# ---- template match: a 1.4 x 1.0 m plate with four 0.24 m holes -------------
HOLE_R = 0.12
HOLES_XY = np.array([[-0.25, 0.20], [0.25, 0.20], [-0.25, -0.20], [0.25, -0.20]])
CELL = 0.01                      # occupancy grid along u, metres
U0, NCELL = -2.5, 500


def plane_frame(c, n):
    """n towards the sensor, u = board right, v = up in the plane (right-handed)."""
    if np.dot(n, -c) < 0:
        n = -n
    v = np.array([0.0, 0.0, 1.0])
    v = v - np.dot(v, n) * n
    v /= np.linalg.norm(v)
    return n, np.cross(v, n), v


def refine_plane(P, c, n, rounds=3, band=0.06, radius=1.3):
    """
    Tukey-weighted refit to EVERY point near the plane, not just the three RANSAC
    happened to sample. A plane fitted through a thin strip of the board is tilted
    off the rest of it, which is what left the left half of the chords outside the
    3 cm band in some of the pictures.
    """
    for _ in range(rounds):
        rel = P - c
        D = rel @ n
        near = np.linalg.norm(rel, axis=1) < radius
        w = np.where(near & (np.abs(D) < band), (1.0 - (D / band) ** 2) ** 2, 0.0)
        if w.sum() < 20:
            break
        cw = (w[:, None] * P).sum(0) / w.sum()
        n2 = np.linalg.svd((P - cw) * np.sqrt(w)[:, None], full_matrices=False)[2][2]
        if np.dot(n2, n) < 0:
            n2 = -n2
        c, n = cw, n2
    if np.dot(n, -c) < 0:
        n = -n
    return c, n


def _ray_v(c, n, v, k):
    az, e = math.atan2(c[1], c[0]), math.radians(RING_EL[k])
    d = np.array([math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)])
    den = float(np.dot(n, d))
    if abs(den) < 1e-3:
        return np.nan
    lam = float(np.dot(n, c)) / den
    return float(np.dot(lam * d - c, v)) if lam > 0 else np.nan


def build_occupancy(P, ring_w, c, n, u, v, thr):
    """Per ring, which stretches of the plane have returns (occ), and which are
    hidden behind something in front of the plane (blk)."""
    rel = P - c
    D, U, V = rel @ n, rel @ u, rel @ v
    box = (np.abs(U) < 2.4) & (np.abs(V) < 1.5)
    on = box & (np.abs(D) < thr)
    front = box & (D > 0.08) & (D < 1.0)
    occ = np.zeros((16, NCELL), bool)
    blk = np.zeros((16, NCELL), bool)
    vk = np.full(16, np.nan)

    def paint(arr, k, xs, h):
        lo = np.clip(((xs - h - U0) / CELL).astype(int), 0, NCELL)
        hi = np.clip(((xs + h - U0) / CELL).astype(int) + 1, 0, NCELL)
        for a_, b_ in zip(lo, hi):
            arr[k, a_:b_] = True

    for k in range(16):
        m = on & (ring_w == k)
        if m.any():
            uk = np.sort(U[m])
            vk[k] = float(np.median(V[m]))
            d = np.diff(uk)
            d = d[d > 1e-4]
            s = float(np.clip(np.median(d) if len(d) else 0.02, 0.012, 0.06))
            paint(occ, k, uk, 0.5 * s + 0.0025)
        mf = front & (ring_w == k)
        if mf.any():
            paint(blk, k, U[mf], 0.05)
    return dict(occ=occ, blk=blk, vk=vk, U=U, V=V, D=D, on=on, box=box)


def _count(cum, K, a, b):
    ia = np.clip(np.rint((a - U0) / CELL).astype(np.int64), 0, NCELL)
    ib = np.clip(np.rint((b - U0) / CELL).astype(np.int64), 0, NCELL)
    return cum[K, ib] - cum[K, ia]


def template_terms(uc, vc, psi, vk, valid, cum_o, cum_b, W=BOARD_W, H=BOARD_H):
    """For each pose and ring: metres of predicted board with no data (miss),
    metres of data where a hole is predicted (viol), and the predicted chord."""
    K = np.arange(16)[None, :]
    vkk = np.where(valid, vk, 0.0)[None, :]
    pl, pr, ln = _chord(uc, vc, psi, vkk, W, H)
    live = (ln > 0) & valid[None, :]
    pl, pr, ln = np.where(live, pl, 0.0), np.where(live, pr, 0.0), np.where(live, ln, 0.0)
    c, s = np.cos(psi), np.sin(psi)
    hole_len = np.zeros(ln.shape)
    occ_holes = np.zeros(ln.shape)
    for hx, hy in HOLES_XY:
        hu = uc + c * hx - s * hy
        hv = vc + s * hx + c * hy
        w = np.sqrt(np.maximum(HOLE_R ** 2 - (vkk - hv) ** 2, 0.0))
        hl = np.maximum(hu - w, pl)
        hr = np.maximum(np.minimum(hu + w, pr), hl)
        act = live & (w > 0)
        hl, hr = np.where(act, hl, 0.0), np.where(act, hr, 0.0)
        hole_len = hole_len + (hr - hl)
        occ_holes = occ_holes + _count(cum_o, K, hl, hr)
    occ_chord = _count(cum_o, K, pl, pr)
    blk_chord = _count(cum_b, K, pl, pr)
    material = ln - hole_len
    # Something in front of the plane can hide PART of the board (a person holding
    # it), so blocked stretches excuse missing data - but only up to a quarter of
    # the chord. Uncapped, a plane yawed off the board put the rest of the board
    # "in front" of it and excused everything, so a 1.4 m template matched a
    # 0.25 m strip at 99%.
    relief = np.minimum(blk_chord * CELL, 0.25 * np.maximum(material, 0.0))
    miss = np.maximum(material - (occ_chord - occ_holes) * CELL - relief, 0.0)
    # Data the template does not account for. Without this a pose that sits where
    # no ring crosses it predicts nothing, so it can neither miss nor violate and
    # scores a perfect zero. Clutter beside the board is unexplained at every pose
    # alike, so it shifts all costs equally and cannot change which pose wins.
    unexp = np.where(valid[None, :], np.maximum(cum_o[K, NCELL] - occ_chord, 0) * CELL, 0.0)
    return miss, occ_holes * CELL, ln, unexp


def template_cost(uc, vc, psi, vk, valid, cum_o, cum_b, sig=0.03, cap=25.0):
    miss, viol, _, unexp = template_terms(uc, vc, psi, vk, valid, cum_o, cum_b)
    # miss and viol saturate: a ring that is simply wrong is wrong by the same
    # amount however wrong. The unexplained term must NOT saturate. Capped, a
    # 0.25 m arc of person and a 1.4 m board chord both sat at the cap, so
    # explaining the whole board was worth nothing more than ignoring it, and a
    # pose far from all the data could win by a hair.
    return (np.minimum((miss / sig) ** 2, cap) + np.minimum((viol / sig) ** 2, cap)
            + unexp / 0.07).sum(1)


def fit_template(P, ring_w, c, n, min_rings):
    n, u, v = plane_frame(c, n)
    thr = 0.03 + 0.004 * max(0.0, float(np.linalg.norm(c)) - 4.0)
    o = build_occupancy(P, ring_w, c, n, u, v, thr)
    vk = o["vk"].copy()
    has = ~np.isnan(vk)
    if has.sum() < 2 or o["on"].sum() < 40:
        return None, f"only {int(o['on'].sum())} points on this plane"
    for k in np.flatnonzero(~has):
        vk[k] = _ray_v(c, n, v, k)
    valid = ~np.isnan(vk)
    z = np.zeros((16, 1), np.int32)
    cum_o = np.concatenate([z, np.cumsum(o["occ"], 1, dtype=np.int32)], 1)
    cum_b = np.concatenate([z, np.cumsum(o["blk"], 1, dtype=np.int32)], 1)

    def evaluate(UC, VC, PS):
        out = np.empty(len(UC))
        for i in range(0, len(UC), 12000):
            sl = slice(i, i + 12000)
            out[sl] = template_cost(UC[sl, None], VC[sl, None], PS[sl, None], vk, valid, cum_o, cum_b)
        return out

    cols = np.flatnonzero(o["occ"].any(0))
    umin, umax = U0 + cols.min() * CELL, U0 + cols.max() * CELL
    vmin, vmax = float(vk[has].min()), float(vk[has].max())
    g = np.meshgrid(np.arange(umin - 0.5, umax + 0.5, 0.03), np.arange(vmin - 0.7, vmax + 0.7, 0.03),
                    np.radians(np.arange(-14, 14.1, 2.0)) + 1e-4, indexing="ij")
    UC, VC, PS = (x.ravel() for x in g)
    cost = evaluate(UC, VC, PS)
    # Refine around the single best pose only. The coarse search can find several
    # nearly equal poses far apart (the hole pattern repeats every 0.4-0.5 m); a
    # fine grid spanning all of them gives a posterior MEAN that sits between the
    # modes, on a pose that matches nothing.
    i0 = int(np.argmin(cost))
    keep = ((cost <= cost.min() + 12.0) & (np.abs(UC - UC[i0]) < 0.12)
            & (np.abs(VC - VC[i0]) < 0.20) & (np.abs(PS - PS[i0]) < math.radians(6)))
    lo = [UC[keep].min() - 0.03, VC[keep].min() - 0.03, PS[keep].min() - math.radians(2)]
    hi = [UC[keep].max() + 0.03, VC[keep].max() + 0.03, PS[keep].max() + math.radians(2)]
    st = np.array([0.005, 0.005, math.radians(0.5)])
    while np.prod([(hi[i] - lo[i]) / st[i] + 1 for i in range(3)]) > 150000:
        st = st * 1.4
    g = np.meshgrid(*[np.arange(lo[i], hi[i] + st[i] / 2, st[i]) for i in range(3)], indexing="ij")
    UC, VC, PS = (x.ravel() for x in g)
    cost = evaluate(UC, VC, PS)
    cmin = float(cost.min())
    w = np.exp(-0.5 * (cost - cmin))
    w /= w.sum()
    mu = [float((w * x).sum()) for x in (UC, VC, PS)]
    sd = [float(np.sqrt((w * (x - m) ** 2).sum())) for x, m in zip((UC, VC, PS), mu)]
    uc, vc, psi = mu

    miss, viol, ln, _ = (a[0] for a in template_terms(
        np.array([[uc]]), np.array([[vc]]), np.array([[psi]]), vk, valid, cum_o, cum_b))
    bad = miss + viol
    cross = ln > 0.15
    match = float(1.0 - bad[cross].sum() / ln[cross].sum()) if cross.any() else 0.0
    cov = np.where(ln > 0, 1.0 - bad / np.maximum(ln, 1e-6), 0.0)
    n_ok = int(((ln > 0.3) & (cov >= 0.6)).sum())

    ca, sa = math.cos(psi), math.sin(psi)
    corners = np.array([c + (uc + ca * x - sa * y) * u + (vc + sa * x + ca * y) * v
                        for x, y in CORNERS_XY])
    nb = o["on"] & (np.abs(o["U"] - uc) < 0.8) & (np.abs(o["V"] - vc) < 0.6)
    near = o["box"] & (np.abs(o["D"]) < 0.5)
    empty_v = [float(vk[k]) for k in np.flatnonzero(~has) if valid[k] and abs(vk[k] - vc) < 0.8]
    return dict(uc=uc, vc=vc, psi=psi, sd_u=sd[0], sd_v=sd[1], sd_psi=sd[2], cmin=cmin,
                match=match, n_rings=n_ok, n_pts=int(nb.sum()), corners=corners, plane_c=c,
                plane_n=n, u=u, v=v, U=o["U"][o["on"]], V=o["V"][o["on"]], rings=ring_w[o["on"]],
                near=(o["U"][near], o["V"][near], o["D"][near], ring_w[near]),
                empty_v=empty_v, pts3d=P[o["on"]]), "ok"


def refine_with_template(P, ring_w, f, min_rings, rounds=2):
    """
    Let the template decide which points are the board, refit the plane to only
    those, and fit the template again. Starting from a plane fitted to a lopsided
    set of points (part board, part person) the first template can settle on a
    slightly wrong plane and a wrong sideways position; once the plane is fitted
    to the points inside the plate's solid material it comes back.
    """
    for _ in range(rounds):
        c, n, u, v = f["plane_c"], f["plane_n"], f["u"], f["v"]
        rel = P - c
        D, du, dv = rel @ n, rel @ u - f["uc"], rel @ v - f["vc"]
        ca, sa = math.cos(f["psi"]), math.sin(f["psi"])
        x, y = ca * du + sa * dv, -sa * du + ca * dv
        inside = (np.abs(x) < BOARD_W / 2 - 0.03) & (np.abs(y) < BOARD_H / 2 - 0.03)
        for hx, hy in HOLES_XY:
            inside &= np.hypot(x - hx, y - hy) > HOLE_R + 0.03
        sel = inside & (np.abs(D) < 0.08)
        if sel.sum() < 40:
            break
        c2 = P[sel].mean(0)
        n2 = np.linalg.svd(P[sel] - c2, full_matrices=False)[2][2]
        f2, _ = fit_template(P, ring_w, c2, n2, min_rings)
        if f2 is None or f2["match"] < f["match"] - 0.05:
            break
        f = f2
    return f


_DBG = {}          # what the last lidar_board call looked at, for the failure pictures


def lidar_board(cloud, d_cam, window, rng, min_rings, min_match):
    xyz = cloud[:, :3]
    r = np.linalg.norm(xyz, axis=1)
    m = (r > d_cam - window) & (r < d_cam + window) & (xyz[:, 2] > -2.0) & (xyz[:, 2] < 3.0)
    P = xyz[m]
    _DBG.clear()
    _DBG.update(P=P, planes=[], d_cam=d_cam, window=window)
    if len(P) < 60:
        return None, f"only {len(P)} lidar points within {window} m of the camera-measured distance"
    ring_w = ring_index(P)
    # Cluster only to find places to START looking: a voxel at least as big as the
    # gap between neighbouring rings (2 deg of arc, 0.035 x range).
    vox = max(0.20, 0.045 * (d_cam + 2.0))
    _DBG["vox"] = vox
    fits, seen = [], []
    for ci in voxel_clusters(P, vox, 30)[:15]:
        Q = P[ci]
        for sel in vertical_plane_candidates(Q):
            c0, n0 = fit_plane(Q[sel])
            c1, n1 = refine_plane(P, c0, n0)
            if any(np.linalg.norm(c1 - cc) < 0.25 and abs(np.dot(n1, nn)) > 0.995 for cc, nn in seen):
                continue
            seen.append((c1, n1))
            f, msg = fit_template(P, ring_w, c1, n1, min_rings)
            if f is None:
                _DBG["planes"].append((Q[sel], msg))
                continue
            if f["match"] >= 0.5:
                f = refine_with_template(P, ring_w, f, min_rings)
            fits.append(f)
            _DBG["planes"].append((f["pts3d"], f"matches the board {f['match']*100:.0f}%, {f['n_rings']} rings"))
    if not fits:
        return None, "no plane with enough points near the camera-measured distance"
    best_any = max(fits, key=lambda f: (f["match"], f["n_rings"]))
    _DBG["best"] = best_any
    good = [f for f in fits if f["match"] >= min_match and f["n_rings"] >= min_rings]
    if not good:
        return None, (f"best plane matches the board template {best_any['match']*100:.0f}% over "
                      f"{best_any['n_rings']} rings (need {min_match*100:.0f}% and {min_rings})")
    good.sort(key=lambda f: (-f["match"], -f["n_rings"]))
    return good[0], "ok"


# --------------------------------------------------------------------------
# solve
# --------------------------------------------------------------------------
def kabsch(A, B, w):
    w = w / w.sum()
    ca, cb = (w[:, None] * A).sum(0), (w[:, None] * B).sum(0)
    H = (A - ca).T @ (w[:, None] * (B - cb))
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cb - R @ ca


def umeyama(A, B, w):
    """Like kabsch but with a free scale: p_cam = s R p_lidar + t."""
    w = w / w.sum()
    ca, cb = (w[:, None] * A).sum(0), (w[:, None] * B).sum(0)
    Ac = A - ca
    U, S, Vt = np.linalg.svd(Ac.T @ (w[:, None] * (B - cb)))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    sc = float((S * np.array([1, 1, d])).sum() / (w * (Ac ** 2).sum(1)).sum())
    return sc, R, cb - sc * R @ ca


def consistency_report(caps, keep, R, t):
    """
    Checks that need no extrinsic. A rigid transform preserves distances between
    board positions and angles between board normals, so if the camera and the
    LiDAR disagree on those, one of them is placing the board wrongly and no
    extrinsic can reconcile them.
    """
    def nrm(c4):
        n = np.cross(c4[1] - c4[0], c4[3] - c4[0])
        return n / np.linalg.norm(n)

    cl = np.array([caps[i]["A"].mean(0) for i in keep])
    cm = np.array([caps[i]["B"].mean(0) for i in keep])
    nl = np.array([nrm(caps[i]["A"]) for i in keep])
    nc = np.array([nrm(caps[i]["B"]) for i in keep])
    ang = lambda x, y: math.degrees(math.acos(np.clip(np.dot(x, y), -1, 1)))
    rat, dang = [], []
    for a in range(len(keep)):
        for b in range(a + 1, len(keep)):
            dl = float(np.linalg.norm(cl[a] - cl[b]))
            if dl > 0.4:
                rat.append((float(np.linalg.norm(cm[a] - cm[b])) / dl, dl))
                dang.append(ang(nc[a], nc[b]) - ang(nl[a], nl[b]))
    print("\nchecks that do not depend on the extrinsic")
    if len(rat) >= 3:
        r = np.array([x[0] for x in rat])
        print(f"  distance between board positions, camera / LiDAR: median {np.median(r):.3f}, "
              f"middle half {np.percentile(r, 25):.3f}-{np.percentile(r, 75):.3f}  ({len(r)} pairs)")
        print("    1.000 means both place the boards the same distance apart. A median away from 1")
        print("    means one side has a scale problem (focal length, or the marker layout).")
        d = np.array(dang)
        print(f"  angle between board normals, camera minus LiDAR: median {np.median(d):+.1f} deg, "
              f"rms {np.sqrt(np.mean(d ** 2)):.1f} deg")
        print("    near 0 means both agree on how the board is turned; several degrees means one")
        print("    side is mis-estimating the board's orientation.")
    A = np.vstack([caps[i]["A"] for i in keep])
    B = np.vstack([caps[i]["B"] for i in keep])
    w = np.concatenate([[caps[i]["w"]] * 4 for i in keep])
    sc, Rs, ts = umeyama(A, B, w)
    rs = np.array([np.sqrt(np.mean(np.sum(((sc * Rs @ caps[i]["A"].T).T + ts - caps[i]["B"]) ** 2, axis=1)))
                   for i in keep])
    rr = np.array([np.sqrt(np.mean(np.sum(((R @ caps[i]["A"].T).T + t - caps[i]["B"]) ** 2, axis=1)))
                   for i in keep])
    print(f"  allowing a free scale: s = {sc:.3f}, residual median {np.median(rs)*100:.1f} cm "
          f"(rigid: {np.median(rr)*100:.1f} cm)")
    print("    if the residual drops a lot and s is not near 1, a scale error is the cause.")
    print("\nresidual of each capture in the CAMERA frame, predicted minus measured (cm)")
    print("  x right, y down, z forward; bearing = where the board is, left/right of the optical axis")
    order = sorted(keep, key=lambda i: caps[i]["cam"]["dist"])
    for i in order:
        e = ((R @ caps[i]["A"].T).T + t - caps[i]["B"]).mean(0) * 100
        c = caps[i]["B"].mean(0)
        print(f"  {caps[i]['id']}  d {caps[i]['cam']['dist']:.2f} m  bearing {math.degrees(math.atan2(c[0], c[2])):+4.0f} deg"
              f"   x {e[0]:+5.0f}  y {e[1]:+5.0f}  z {e[2]:+5.0f}")


def euler_zyx(R):
    return np.degrees([math.atan2(R[1, 0], R[0, 0]), -math.asin(np.clip(R[2, 0], -1, 1)),
                       math.atan2(R[2, 1], R[2, 2])])


def rot_angle(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def solve_pooled(caps):
    """caps: list of dict(A (4,3) lidar, B (4,3) camera, w float)."""
    keep = list(range(len(caps)))
    for _ in range(4):
        A = np.vstack([caps[i]["A"] for i in keep])
        B = np.vstack([caps[i]["B"] for i in keep])
        w = np.concatenate([[caps[i]["w"]] * 4 for i in keep])
        R, t = kabsch(A, B, w)
        res = np.array([np.sqrt(np.mean(np.sum(((R @ c["A"].T).T + t - c["B"]) ** 2, axis=1)))
                        for c in caps])
        thr = max(0.06, 3.0 * float(np.median(res[keep])))
        new = [i for i in range(len(caps)) if res[i] <= thr]
        if new == keep or len(new) < 3:
            break
        keep = new
    return R, t, keep, res


def bootstrap(caps, keep, R0, n=300, seed=0):
    rng = np.random.default_rng(seed)
    ts, angs = [], []
    for _ in range(n):
        pick = rng.choice(keep, len(keep), replace=True)
        A = np.vstack([caps[i]["A"] for i in pick])
        B = np.vstack([caps[i]["B"] for i in pick])
        w = np.concatenate([[caps[i]["w"]] * 4 for i in pick])
        R, t = kabsch(A, B, w)
        ts.append(t)
        angs.append(rot_angle(R @ R0.T))
    return np.std(ts, axis=0), float(np.sqrt(np.mean(np.square(angs))))


# --------------------------------------------------------------------------
def debug_plot(path, name, f, status=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))
    nu, nv, nd, nr = f["near"]
    ax[0].scatter(nu, nv, c="#cccccc", s=5, label="other points near the plane")
    sc = ax[0].scatter(f["U"], f["V"], c=f["rings"], s=9, cmap="viridis", vmin=0, vmax=15)
    plt.colorbar(sc, ax=ax[0], label="ring (points within the plane band)")
    ca, sa = math.cos(f["psi"]), math.sin(f["psi"])
    pts = [(f["uc"] + ca * x - sa * y, f["vc"] + sa * x + ca * y)
           for x, y in list(CORNERS_XY) + [CORNERS_XY[0]]]
    ax[0].plot(*zip(*pts), "r-", lw=1.5, label="board template (1.4 x 1.0 m)")
    th = np.linspace(0, 2 * np.pi, 60)
    for j, (hx, hy) in enumerate(HOLES_XY):
        hu = f["uc"] + ca * hx - sa * hy
        hv = f["vc"] + sa * hx + ca * hy
        ax[0].plot(hu + HOLE_R * np.cos(th), hv + HOLE_R * np.sin(th), "r--", lw=0.9,
                   label="holes" if j == 0 else None)
    for vv in f["empty_v"]:
        ax[0].axhline(vv, color="0.55", ls=":", lw=0.8)
    ax[0].set_aspect("equal")
    ax[0].grid(alpha=.3)
    ax[0].set_title(f"{name}  {status}\nmatches the template {f['match']*100:.0f}%, "
                    f"{f['n_rings']} rings, vertical sd {f['sd_v']*100:.1f} cm", fontsize=10)
    ax[0].set_xlabel("u, board right (m)")
    ax[0].set_ylabel("v, up (m)")
    ax[0].legend(fontsize=7, loc="upper right")
    sc2 = ax[1].scatter(nv, nd, c=nr, s=6, cmap="viridis", vmin=0, vmax=15)
    ax[1].axhspan(-0.03, 0.03, color="#ffcccc", alpha=.5, label="plane band")
    ax[1].set_title("side view: distance from the plane (+ = towards the sensor) against height")
    ax[1].set_xlabel("v, up (m)")
    ax[1].set_ylabel("off-plane distance (m)")
    ax[1].set_ylim(-0.5, 0.5)
    ax[1].grid(alpha=.3)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=95)
    plt.close(fig)


def debug_fail_plot(path, name, info, why):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    P = info.get("P")
    if P is None or len(P) == 0:
        return
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.5))
    ax[0].scatter(P[:, 0], P[:, 1], c=P[:, 2], s=4, cmap="viridis")
    az = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    el = np.degrees(np.arctan2(P[:, 2], np.hypot(P[:, 0], P[:, 1])))
    ax[1].scatter(az, el, c="#cccccc", s=4)
    for i, (Q, msg) in enumerate(info["planes"][:8]):
        lab = f"plane {i}: {len(Q)} pts - {msg[:46]}"
        ax[0].scatter(Q[:, 0], Q[:, 1], s=14, label=lab)
        ax[1].scatter(np.degrees(np.arctan2(Q[:, 1], Q[:, 0])),
                      np.degrees(np.arctan2(Q[:, 2], np.hypot(Q[:, 0], Q[:, 1]))), s=14)
    ax[0].set_aspect("equal")
    ax[0].set_title(f"{name}  top-down, points within {info['window']:.1f} m of the camera-measured "
                    f"{info['d_cam']:.1f} m\ncolour = height; coloured blobs = planes tried "
                    f"(voxel {info.get('vox', 0):.2f} m)", fontsize=9)
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    ax[0].grid(alpha=.3)
    ax[0].legend(fontsize=6, loc="best")
    ax[1].set_title("face-on: azimuth against elevation (16 rings = 16 lines)\n" + why[:90], fontsize=9)
    ax[1].set_xlabel("azimuth (deg)")
    ax[1].set_ylabel("elevation (deg)")
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=95)
    plt.close(fig)


def run(a):
    import cv2
    data = Path(a.data)
    K = np.array([[a.fx, 0, a.cx], [0, a.fy, a.cy], [0, 0, 1.0]])
    ids = tuple(int(x) for x in a.ids.split(","))
    rng = np.random.default_rng(a.seed)
    pngs = sorted(data.glob("cam_s*.png"))
    if a.limit:
        pngs = pngs[:a.limit]
    dbg = Path(a.debug_dir) if a.debug_dir else None
    if dbg:
        dbg.mkdir(parents=True, exist_ok=True)

    caps, rows, nfail = [], [], 0
    print(f"{len(pngs)} captures in {data}\n")
    for i, png in enumerate(pngs):
        cid = png.stem.replace("cam_", "")
        cam, cmsg = camera_board_pose(png, K, ids)
        if cam is None:
            rows.append((cid, f"CAMERA: {cmsg}"))
            print(f"  {cid}  camera: {cmsg}")
            continue
        txt = list((data / f"cam_{cid}_pcd").glob("*.txt"))
        if not txt:
            rows.append((cid, "no cloud file"))
            continue
        cloud = np.loadtxt(txt[0])
        f, lmsg = lidar_board(cloud, cam["dist"], a.range_window, rng, a.min_rings, a.min_match)
        if f is None:
            rows.append((cid, f"LIDAR: {lmsg}"))
            print(f"  {cid}  camera ok (d={cam['dist']:.2f} m, {cam['reproj']:.2f} px)  lidar: {lmsg}")
            if dbg and nfail < a.debug_n:
                debug_fail_plot(dbg / f"{cid}_LIDAR_FAIL.png", cid, _DBG, lmsg)
                if "best" in _DBG:
                    debug_plot(dbg / f"{cid}_LIDAR_BEST.png", cid, _DBG["best"], "REJECTED - best candidate")
                nfail += 1
            continue
        if IPPE_LIDAR and cam.get("alt") is not None:
            cam, imsg = ippe_choose(cam, f)
            print(f"  {cid}  {imsg}")
            if cam is None:
                rows.append((cid, f"CAMERA: {imsg}"))
                continue
        wcap = 1.0 / (0.02 ** 2 + (1.25 * f["sd_v"]) ** 2)   # sd_v measured ~1.2x optimistic on synthetic data
        caps.append(dict(id=cid, A=f["corners"], B=cam["corners"], w=wcap, fit=f, cam=cam))
        rows.append((cid, "ok"))
        print(f"  {cid}  OK  d={cam['dist']:.2f} m  cam {cam['reproj']:.2f} px | "
              f"lidar {f['n_pts']} board points, {f['n_rings']} rings, matches the template "
              f"{f['match']*100:.0f}%, vertical sd {f['sd_v']*100:.1f} cm")
        if dbg and len(caps) <= a.debug_n:
            debug_plot(dbg / f"{cid}.png", cid, f, "accepted")

    print(f"\n{len(caps)} of {len(pngs)} captures usable")
    if len(caps) < 3:
        print("Not enough usable captures to solve. The reasons above say what failed on each.")
        return 1
    R, t, keep, res = solve_pooled(caps)
    sd_t, sd_ang = bootstrap(caps, keep, R, seed=a.seed)
    eu = euler_zyx(R)
    axis_l = R.T @ np.array([0, 0, 1.0])
    cam_pos = -R.T @ t
    az_cam = math.degrees(math.atan2(axis_l[1], axis_l[0]))
    print(f"{len(keep)} captures kept after outlier rejection "
          f"({len(caps) - len(keep)} rejected)\n")
    print("T_cam_from_lidar  (p_cam = R p_lidar + t)")
    print(np.array2string(R, precision=5, suppress_small=True))
    print(f"t              = [{t[0]:.3f} {t[1]:.3f} {t[2]:.3f}] m   |t| = {np.linalg.norm(t):.3f} m")
    print(f"euler zyx      = [{eu[0]:.2f} {eu[1]:.2f} {eu[2]:.2f}] deg")
    print(f"camera axis    = azimuth {az_cam:.1f} deg, elevation "
          f"{math.degrees(math.asin(axis_l[2])):.1f} deg in the LiDAR frame")
    print(f"camera position in the LiDAR frame = [{cam_pos[0]:.3f} {cam_pos[1]:.3f} {cam_pos[2]:.3f}] m")
    print(f"bootstrap over captures: t sd = [{sd_t[0]*100:.1f} {sd_t[1]*100:.1f} {sd_t[2]*100:.1f}] cm, "
          f"rotation sd = {sd_ang:.2f} deg")
    kept = np.array([res[i] for i in keep])
    print(f"corner residual: median {np.median(kept)*100:.1f} cm, max {kept.max()*100:.1f} cm")
    if np.median(kept) > 0.08:
        print("  ! the captures do not agree with each other. That usually means some of them")
        print("    accepted the wrong object as the board - check the pictures of the worst ones.")
    consistency_report(caps, keep, R, t)
    print("\nper-capture corner residual after the solve (largest first):")
    for i in np.argsort(-res):
        print(f"  {caps[i]['id']}  {res[i]*100:6.1f} cm  {'kept' if i in keep else 'REJECTED'}")
    out = dict(T_cam_from_lidar=np.block([[R, t[:, None]], [np.zeros((1, 3)), 1]]).tolist(),
               R=R.tolist(), t=t.tolist(), euler_zyx_deg=eu.tolist(),
               camera_axis_azimuth_deg=az_cam, camera_position_in_lidar=cam_pos.tolist(),
               bootstrap_t_sd_m=sd_t.tolist(), bootstrap_rot_sd_deg=sd_ang,
               captures_used=[caps[i]["id"] for i in keep],
               frames="LiDAR x fwd,y left,z up -> OpenCV camera of the rectified pinhole image",
               board=dict(W=BOARD_W, H=BOARD_H))
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {a.out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--fx", type=float, default=831.4)
    ap.add_argument("--fy", type=float, default=831.4)
    ap.add_argument("--cx", type=float, default=1440.0)
    ap.add_argument("--cy", type=float, default=1920.0)
    ap.add_argument("--ids", default="42,55,68,81")
    ap.add_argument("--range-window", type=float, default=2.2,
                    help="LiDAR search window around the camera-measured board "
                         "distance; covers the LiDAR-to-camera offset")
    ap.add_argument("--min-rings", type=int, default=3)
    ap.add_argument("--min-match", type=float, default=0.75,
                    help="fraction of the 1.4x1.0 m board-with-holes template the LiDAR must reproduce")
    ap.add_argument("--debug-dir", default=None)
    ap.add_argument("--debug-n", type=int, default=15)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="extrinsic_board.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tilt-max", type=float, default=0.0,
                    help="also search LiDAR planes tilted up to this many degrees from vertical "
                         "(boards held tilted back/forward); 0 = vertical only, as before")
    ap.add_argument("--ippe-lidar", action="store_true",
                    help="when the two planar (IPPE) camera poses differ, choose the one whose board "
                         "normal matches the LiDAR plane instead of rejecting / trusting reprojection")
    a = ap.parse_args()
    global TILT_MAX, IPPE_LIDAR
    TILT_MAX = a.tilt_max
    IPPE_LIDAR = a.ippe_lidar
    raise SystemExit(run(a))


if __name__ == "__main__":
    main()