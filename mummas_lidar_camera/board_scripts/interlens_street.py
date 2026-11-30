"""
Rotation of one lens in the LiDAR 1 frame from a neighbouring, already calibrated lens,
using image features on distant scenery in a street clip (no board, no LiDAR).

How it works
  1. Same video frame from both lenses (the Insta360 Pro 2 lens files are frame-synced;
     check this with --validate on a pair whose rotations are both known).
  2. For the pair, a virtual pinhole view is built that looks along the bisector of the two
     lens axes, level with the LiDAR horizon. Each lens image is resampled into it through
     that lens's model and rotation (for the unknown lens: the current guess). In that view
     both images look alike, so SIFT matches well.
  3. Only the part of the view above --min-elev (default 0 deg, i.e. at or above the LiDAR
     horizon: buildings, trees, poles, not the vehicle or the road) is used, and matches must
     agree with a homography to --ransac px. With the lens centres about 7 cm apart, a
     scene point at 12 m or more moves by under 0.35 deg between the lenses, so the two
     lenses see it in (nearly) the same direction. Nearer points fail the RANSAC.
  4. Each match gives: a world direction from the known lens (exact under its model) and a
     raw fisheye pixel in the unknown lens (where it really is in that image). The unknown
     lens's rotation (and, with --fit-lens, its focal scale c and edge term a) is fitted by
     projecting the directions into it and comparing with those pixels.

Lens models: the Mei model of an omni JSON with the normalised point multiplied by
c (1 + a theta^2) (as in lens_radial_fit.py). For a calibrated lens these come from its
results/extrinsic_L1_lensN_radial.json; for the unknown lens from --unknown-omni and the fit.

Convention: p_cam = R p_lidar (+ t); rotations only here.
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


def load_known(ext_path, repo_root):
    E = json.loads(Path(ext_path).read_text())
    L = E["lens"]
    omni = Path(L["omni"])
    if not omni.is_absolute():
        omni = Path(repo_root) / omni
    K, D, xi = lrf.load_lens(omni)
    return dict(R=np.array(E["R"]), K=K, D=D, xi=xi, a=L["radial_a"], b=L.get("radial_b", 0.0),
                c=L.get("focal_scale_c", 1.0))


def grab_many(video, times, offset=0):
    """Frames at the given times, read sequentially from the start (seeking in HEVC is not frame-exact).
    offset: extra frames added to every index (to test the lens files' synchronisation)."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    want = {int(round(t * fps)) + offset: t for t in times}
    out, i = {}, 0
    last = max(want)
    while i <= last:
        ok = cap.grab()
        if not ok:
            break
        if i in want:
            ok, fr = cap.retrieve()
            if fr.shape[1] > fr.shape[0]:
                fr = cv2.rotate(fr, cv2.ROTATE_90_COUNTERCLOCKWISE)
            out[want[i]] = fr
        i += 1
    cap.release()
    missing = [t for t in times if t not in out]
    if missing:
        raise RuntimeError(f"cannot read {video} at {missing}")
    return out


def virtual_rays(RA, RB, size, fov):
    """World (LiDAR) directions of the virtual view's pixels, and its rotation."""
    za = RA.T @ [0, 0, 1.0]
    zb = RB.T @ [0, 0, 1.0]
    fwd = za + zb
    fwd[2] = 0.0
    fwd /= np.linalg.norm(fwd)
    up = np.array([0, 0, 1.0])
    right = np.cross(fwd, up)          # camera x (right) in world
    down = -up
    Rv = np.vstack([right, down, fwd])  # world -> virtual camera
    f = (size / 2) / math.tan(math.radians(fov / 2))
    u, v = np.meshgrid(np.arange(size), np.arange(size))
    d = np.stack([(u - size / 2) / f, (v - size / 2) / f, np.ones_like(u, float)], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1)[:, None]
    return d @ Rv, Rv, f


def render(img, Dw, lens, size):
    uv, th = lrf.mei(Dw @ lens["R"].T, lens["K"], lens["D"], lens["xi"], lens["a"], lens["b"], lens["c"])
    bad = th > 100
    mx = uv[:, 0].astype(np.float32).reshape(size, size)
    my = uv[:, 1].astype(np.float32).reshape(size, size)
    mx[bad.reshape(size, size)] = -1
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=0)
    return out, uv.reshape(size, size, 2)


def match_pair(imgA, lensA, imgB, lensB, size, fov, min_elev, ransac):
    Dw, Rv, f = virtual_rays(lensA["R"], lensB["R"], size, fov)
    vA, _ = render(imgA, Dw, lensA, size)
    vB, uvB = render(imgB, Dw, lensB, size)
    gA, gB = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (vA, vB))
    vlim = int(size / 2 - f * math.tan(math.radians(min_elev)))   # rows above this are at or above min_elev
    mask = np.zeros((size, size), np.uint8)
    mask[:max(vlim, 1)] = 255
    mask[(gA == 0) | (gB == 0)] = 0
    sift = cv2.SIFT_create(nfeatures=6000)
    kA, dA = sift.detectAndCompute(gA, mask)
    kB, dB = sift.detectAndCompute(gB, mask)
    if dA is None or dB is None or len(kA) < 20 or len(kB) < 20:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m12 = bf.knnMatch(dA, dB, k=2)
    m21 = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(dB, dA, k=2) if len(m) == 2}
    good = [m[0] for m in m12 if len(m) == 2 and m[0].distance < 0.75 * m[1].distance
            and m21.get(m[0].trainIdx) == m[0].queryIdx]
    if len(good) < 15:
        return None
    pA = np.float32([kA[m.queryIdx].pt for m in good])
    pB = np.float32([kB[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(pA, pB, cv2.RANSAC, ransac)
    if H is None:
        return None
    inl = inl.ravel().astype(bool)
    pA, pB = pA[inl], pB[inl]
    # world direction of A's matches (A's model is trusted)
    dirA = np.c_[(pA - size / 2) / f, np.ones(len(pA))]
    dirA = (dirA / np.linalg.norm(dirA, axis=1)[:, None]) @ Rv
    # B's real fisheye pixel at its match (bilinear in the stored map)
    mx = np.ascontiguousarray(pB[:, :1], np.float32)
    my = np.ascontiguousarray(pB[:, 1:], np.float32)
    uB = np.c_[cv2.remap(uvB[..., 0].astype(np.float32), mx, my, cv2.INTER_LINEAR).ravel(),
               cv2.remap(uvB[..., 1].astype(np.float32), mx, my, cv2.INTER_LINEAR).ravel()]
    return dict(dirA=dirA, uB=uB, n_raw=len(good), n_inl=int(inl.sum()), vA=vA, vB=vB, pA=pA, pB=pB)


def fit(obs, lensB, fit_lens, fix=None):
    """obs: list of (dirA, uB). Fit rotation of B (and c, a with fit_lens)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot
    D = np.vstack([o[0] for o in obs])
    U = np.vstack([o[1] for o in obs])
    p0 = np.r_[Rot.from_matrix(lensB["R"]).as_rotvec(), [lensB["c"], lensB["a"]] if fit_lens else []]

    def unpack(p):
        R = Rot.from_rotvec(p[:3]).as_matrix()
        c, a = (p[3], p[4]) if fit_lens else (lensB["c"], lensB["a"])
        return R, c, a

    def fun(p):
        R, c, a = unpack(p)
        uv, _ = lrf.mei(D @ R.T, lensB["K"], lensB["D"], lensB["xi"], a, lensB["b"], c)
        return (uv - U).ravel()

    sol = least_squares(fun, p0, loss="soft_l1", f_scale=3.0)
    R, c, a = unpack(sol.x)
    e = np.hypot(*fun(sol.x).reshape(-1, 2).T)
    return R, c, a, e


def axis_az_el(R):
    z = R.T @ [0, 0, 1.0]
    return math.degrees(math.atan2(z[1], z[0])), math.degrees(math.asin(z[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True, help="folder with lensN.mp4")
    ap.add_argument("--known", required=True, action="append",
                    help="N=path/to/extrinsic_L1_lensN_radial.json for each calibrated neighbour (repeat)")
    ap.add_argument("--unknown", required=True, type=int, help="lens number to solve")
    ap.add_argument("--unknown-ext", default=None, help="validation: the unknown lens's own radial extrinsic (its model is used, fixed, and its R is the answer to compare with)")
    ap.add_argument("--unknown-omni", default=None, help="omni JSON for the unknown lens (when it has no extrinsic)")
    ap.add_argument("--init-c", type=float, default=1.0, help="initial focal scale of --unknown-omni")
    ap.add_argument("--fit-lens", action="store_true", help="also fit the unknown lens's focal scale c and edge term a")
    ap.add_argument("--times", default="3,6,9,12,15,18,21")
    ap.add_argument("--frame-offset", type=int, default=0, help="frames added to the unknown lens's frame index (sync test)")
    ap.add_argument("--size", type=int, default=1400)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--min-elev", type=float, default=0.0)
    ap.add_argument("--ransac", type=float, default=4.0)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out", required=True)
    ap.add_argument("--debug-dir", default=None)
    a = ap.parse_args()
    from scipy.spatial.transform import Rotation as Rot

    clip = Path(a.clip)
    known = {}
    for k in a.known:
        n, p = k.split("=", 1)
        known[int(n)] = load_known(p, a.repo)

    truth = None
    if a.unknown_ext:
        lensU = load_known(a.unknown_ext, a.repo)
        truth = lensU["R"].copy()
    else:
        K, D, xi = lrf.load_lens(a.unknown_omni)
        lensU = dict(K=K, D=D, xi=xi, a=0.0, b=0.0, c=a.init_c)
    # initial rotation of the unknown lens: halfway between its neighbours (or perturbed truth)
    Rs = [known[n]["R"] for n in known]
    if truth is not None:
        R0 = Rot.from_rotvec([0.03, -0.03, 0.02]).as_matrix() @ truth   # start ~2.5 deg off, so the answer is not handed over
    elif len(Rs) == 2:
        rot = Rot.from_matrix(np.stack(Rs))
        R0 = (rot[0] * Rot.from_rotvec(0.5 * (rot[0].inv() * rot[1]).as_rotvec())).as_matrix()
    else:
        raise SystemExit("give two neighbours, or --unknown-ext for validation")
    lensU["R"] = R0
    print(f"unknown lens {a.unknown}: start axis az/el {axis_az_el(R0)[0]:.1f}/{axis_az_el(R0)[1]:.1f} deg")

    times = [float(x) for x in a.times.split(",")]
    frames = {n: grab_many(clip / f"lens{n}.mp4", times) for n in known}
    frames[a.unknown] = grab_many(clip / f"lens{a.unknown}.mp4", times, a.frame_offset)
    dbg = Path(a.debug_dir) if a.debug_dir else None
    if dbg:
        dbg.mkdir(parents=True, exist_ok=True)

    per_nb = {}
    for it in range(3):          # re-render with the updated guess so the views line up better each round
        obs_all, per_nb = [], {}
        for n, lk in known.items():
            obs = []
            for t in times:
                m = match_pair(frames[n][t], lk, frames[a.unknown][t], lensU, a.size, a.fov, a.min_elev, a.ransac)
                if m is None:
                    continue
                obs.append((m["dirA"], m["uB"]))
                if dbg and it == 2:
                    vis = cv2.drawMatches(m["vA"], [cv2.KeyPoint(float(x), float(y), 5) for x, y in m["pA"]],
                                          m["vB"], [cv2.KeyPoint(float(x), float(y), 5) for x, y in m["pB"]],
                                          [cv2.DMatch(i, i, 0) for i in range(len(m["pA"]))], None,
                                          matchColor=(0, 255, 0), flags=2)
                    cv2.imwrite(str(dbg / f"pair_{n}_{a.unknown}_t{t:g}.jpg"), cv2.resize(vis, None, fx=0.5, fy=0.5))
            per_nb[n] = obs
            obs_all += obs
        if not obs_all:
            raise SystemExit("no matches")
        R, c, aa, e = fit(obs_all, lensU, a.fit_lens)
        lensU.update(R=R, c=c, a=aa)
        print(f"round {it + 1}: {sum(len(o[0]) for o in obs_all)} matches, median error {np.median(e):.1f} px, "
              f"axis az/el {axis_az_el(R)[0]:.2f}/{axis_az_el(R)[1]:.2f} deg, c {c:.4f}, a {aa:+.4f}")

    # each neighbour on its own, lens model held at the joint result
    single = {}
    for n, obs in per_nb.items():
        if not obs:
            continue
        Rn, _, _, en = fit(obs, dict(lensU), False)
        single[n] = Rn
        print(f"  from lens {n} alone: {sum(len(o[0]) for o in obs)} matches in {len(obs)} frames, median {np.median(en):.1f} px, "
              f"axis az/el {axis_az_el(Rn)[0]:.2f}/{axis_az_el(Rn)[1]:.2f} deg, {cb_angle(Rn, lensU['R']):.2f} deg from the joint result")
    if len(single) == 2:
        r = list(single.values())
        print(f"  the two neighbours disagree by {cb_angle(r[0], r[1]):.2f} deg")
    if truth is not None:
        print(f"\nVALIDATION: solved rotation differs from the board-solved one by {cb_angle(lensU['R'], truth):.2f} deg "
              f"(axis az/el truth {axis_az_el(truth)[0]:.2f}/{axis_az_el(truth)[1]:.2f})")

    out = dict(lens=a.unknown, R=lensU["R"].tolist(), focal_scale_c=float(lensU["c"]), radial_a=float(lensU["a"]),
               omni=str(a.unknown_omni or a.unknown_ext), neighbours=list(known),
               single_neighbour_R={str(k): v.tolist() for k, v in single.items()}, times=times,
               axis_az_el_deg=axis_az_el(lensU["R"]), fit_lens=a.fit_lens,
               note="rotation only, from distant street features matched with calibrated neighbours")
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


def cb_angle(R1, R2):
    return math.degrees(math.acos(np.clip((np.trace(R1 @ R2.T) - 1) / 2, -1, 1)))


if __name__ == "__main__":
    main()
