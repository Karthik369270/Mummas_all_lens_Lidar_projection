"""
LiDAR-to-camera extrinsic from LiDAR marker positions and image marker pixels.

calibrate_board.py matches 3D board corners from the camera (PnP on four marker
centres) to 3D corners from the LiDAR template fit. The camera's PnP is the weak
part: its board depth and tilt come from four points 1.1 x 0.7 m apart seen at
5-10 m through a wide-angle lens, and on lenses 2 and 6 its board tilt disagrees
with the LiDAR plane by 10-40 deg.

Here the camera is used only for what it measures well, the DIRECTION to each
marker. The 3D marker centres come from the LiDAR template fit (board frame
(+-0.55, +-0.35) m mapped through the fitted plate pose), and R, t are found by
minimising the reprojection of those points onto the detected marker centres,
pooled over all captures (robust least squares, outlier rejection by capture,
bootstrap over captures).

The LiDAR board search is the same as calibrate_board.py (same code is called).
Markers are labelled by their ArUco id (42 TL, 55 TR, 68 BL, 81 BR), not by
image position. The planar IPPE ambiguity does not matter here: the camera pose
is used only for the board distance that centres the LiDAR search window.

Convention: p_cam = R p_lidar + t, camera = OpenCV frame of the rectified
pinhole image (same as calibrate_board.py).
"""
import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_board_v2 as cb  # noqa: E402

# As seen in every September image of lenses 2, 3, 5, 6: 42 TL, 81 TR, 68 BL, 55 BR.
# (CLAUDE.md says 55 TR / 81 BR; the images say otherwise.)
ID_XY = {42: (-0.55, 0.35), 81: (0.55, 0.35), 68: (-0.55, -0.35), 55: (0.55, -0.35)}


def marker_pixels(png):
    import cv2
    gray = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    corners, ids = cb._aruco_detect(gray)
    out = {}
    if ids is None:
        return out
    for c, i in zip(corners, ids.flatten()):
        if int(i) in ID_XY and int(i) not in out:
            out[int(i)] = cb._centre(c.reshape(4, 2).astype(float))
    return out


def lidar_markers(f):
    """Marker centres in the LiDAR frame, from the template fit (same mapping as its corners)."""
    c, u, v = f["plane_c"], f["u"], f["v"]
    ca, sa = math.cos(f["psi"]), math.sin(f["psi"])
    return {k: c + (f["uc"] + ca * x - sa * y) * u + (f["vc"] + sa * x + ca * y) * v
            for k, (x, y) in ID_XY.items()}


def collect(a, K):
    data = Path(a.data)
    rng = np.random.default_rng(a.seed)
    caps = []
    pngs = sorted(data.glob("cam_s*.png"))
    print(f"{len(pngs)} captures in {data}\n")
    for png in pngs:
        cid = png.stem.replace("cam_", "")
        pix = marker_pixels(png)
        cam, cmsg = cb.camera_board_pose(png, K, tuple(ID_XY))
        if cam is None:
            print(f"  {cid}  camera: {cmsg}  (markers seen: {sorted(pix)})")
            continue
        # position labelling (what calibrate_board uses) vs id labelling
        lab = np.array([pix[k] for k in (42, 81, 68, 55)])
        if not (lab[0, 0] < lab[1, 0] and lab[2, 0] < lab[3, 0] and lab[0, 1] < lab[2, 1] and lab[1, 1] < lab[3, 1]):
            print(f"  {cid}  note: marker ids are not in TL TR BL BR order in the image")
        txt = list((data / f"cam_{cid}_pcd").glob("*.txt"))
        if not txt:
            print(f"  {cid}  no cloud file")
            continue
        f, lmsg = cb.lidar_board(np.loadtxt(txt[0]), cam["dist"], a.range_window, rng, a.min_rings, a.min_match)
        if f is None:
            print(f"  {cid}  camera ok (d={cam['dist']:.2f} m)  lidar: {lmsg}")
            continue
        P = lidar_markers(f)
        ks = sorted(pix)
        caps.append(dict(id=cid, png=str(png), ids=ks,
                         X=np.array([P[k] for k in ks]), x=np.array([pix[k] for k in ks]),
                         d=cam["dist"], sd_v=f["sd_v"], cam_corners=cam["corners"],
                         lidar_corners=f["corners"], pts3d=f["pts3d"], match=f["match"],
                         n_rings=f["n_rings"]))
        print(f"  {cid}  OK  d={cam['dist']:.2f} m | lidar {f['n_rings']} rings, template {f['match']*100:.0f}%, "
              f"vertical sd {f['sd_v']*100:.1f} cm")
    return caps


def project(R, t, K, X):
    Y = X @ R.T + t
    return (Y[:, :2] / Y[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]], Y[:, 2]


def sigma_px(c, f):
    """Pixel noise expected from the LiDAR placement (2 cm, plus the template's vertical sd) at this range."""
    s_m = math.hypot(0.02, 1.25 * c["sd_v"])
    return math.hypot(1.0, f * s_m / c["d"])


def scaled_K(K, s):
    return np.array([[K[0, 0] * s, 0, K[0, 2]], [0, K[1, 1] * s, K[1, 2]], [0, 0, 1.0]])


def solve(caps, idx, K, x0, free_focal=False, cam_pos=None):
    """
    Returns x = rotvec(3), t(3), focal scale(1). Free parameters: the rotation,
    t unless cam_pos (camera centre in the LiDAR frame) is given, and the focal
    scale only with free_focal. With cam_pos fixed, t = -R cam_pos.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot
    f = K[0, 0]
    sig = [sigma_px(caps[i], f) for i in idx]
    x0 = np.r_[x0[:6], (x0[6] if len(x0) > 6 else 1.0)]

    def unpack(p):
        R = Rot.from_rotvec(p[:3]).as_matrix()
        if cam_pos is None:
            t, k = p[3:6], 6
        else:
            t, k = -R @ cam_pos, 3
        return R, t, (p[k] if free_focal else x0[6])

    p0 = x0[:3]
    if cam_pos is None:
        p0 = np.r_[p0, x0[3:6]]
    if free_focal:
        p0 = np.r_[p0, x0[6]]

    def fun(p):
        R, t, sc = unpack(p)
        Kp = scaled_K(K, sc)
        out = []
        for i, s in zip(idx, sig):
            uv, z = project(R, t, Kp, caps[i]["X"])
            r = (uv - caps[i]["x"]) / s
            r[z <= 0.1] = 1e3
            out.append(r.ravel())
        return np.concatenate(out)

    lo, hi = np.full(len(p0), -np.inf), np.full(len(p0), np.inf)
    if free_focal:
        lo[-1], hi[-1] = 0.7, 1.4          # focal scale kept physical
        p0[-1] = np.clip(p0[-1], 0.71, 1.39)
    sol = least_squares(fun, p0, loss="soft_l1", f_scale=1.0, bounds=(lo, hi))
    R, t, sc = unpack(sol.x)
    return np.r_[Rot.from_matrix(R).as_rotvec(), t, sc]


def resid_deg(caps, i, R, t, K):
    uv, _ = project(R, t, K, caps[i]["X"])
    return float(np.degrees(np.sqrt(np.mean(np.sum((uv - caps[i]["x"]) ** 2, axis=1)))) / K[0, 0])


def draw(path, c, R, t, K):
    import cv2
    img = cv2.imread(c["png"])
    uv, z = project(R, t, K, c["pts3d"])
    for (u, v), zz in zip(uv, z):
        if zz > 0:
            cv2.circle(img, (int(u), int(v)), 2, (0, 255, 255), -1)
    luv, _ = project(R, t, K, c["lidar_corners"])
    cv2.polylines(img, [luv.astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), 2)
    puv, _ = project(R, t, K, c["X"])
    for (a, b), (p, q) in zip(c["x"], puv):
        cv2.drawMarker(img, (int(a), int(b)), (0, 255, 0), cv2.MARKER_CROSS, 30, 3)
        cv2.circle(img, (int(p), int(q)), 12, (0, 0, 255), 3)
    lo = np.floor(np.vstack([luv, c["x"]]).min(0) - 150).astype(int).clip(0)
    hi = np.ceil(np.vstack([luv, c["x"]]).max(0) + 150).astype(int)
    hi = np.minimum(hi, [img.shape[1], img.shape[0]])
    crop = img[lo[1]:hi[1], lo[0]:hi[0]]
    if crop.size == 0:
        crop = img
    cv2.putText(crop, f"{c['id']} d {c['d']:.1f} m  green+ = ArUco centre, red o = LiDAR marker",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(path), crop)


def run(a):
    from scipy.spatial.transform import Rotation as Rot
    K = np.array([[a.fx, 0, a.cx], [0, a.fy, a.cy], [0, 0, 1.0]])
    cb.TILT_MAX = a.tilt_max
    cb.IPPE_LIDAR = True        # keep ambiguous-pose captures: only the distance is used
    cache = Path(a.cache) if a.cache else None
    if cache and cache.exists():
        caps = pickle.loads(cache.read_bytes())
        print(f"loaded {len(caps)} captures from {cache}")
    else:
        caps = collect(a, K)
        if cache:
            cache.write_bytes(pickle.dumps(caps))
    print(f"\n{len(caps)} captures with markers and a LiDAR board")
    if len(caps) < 3:
        print("not enough captures")
        return 1

    # start: Kabsch of LiDAR markers onto the camera's PnP markers (only a starting point)
    A = np.vstack([c["lidar_corners"] for c in caps])
    B = np.vstack([c["cam_corners"] for c in caps])
    R0, t0 = cb.kabsch(A, B, np.ones(len(A)))
    x0 = np.r_[Rot.from_matrix(R0).as_rotvec(), t0, 1.0]
    C = np.array([float(v) for v in a.cam_pos.split(",")]) if a.cam_pos else None
    if C is not None:
        print(f"camera position FIXED at {C.tolist()} m in the LiDAR frame; solving rotation"
              + (" and focal scale" if a.free_focal else " only"))
        # start the rotation from the free solve; from the rough Kabsch start it can fall
        # into a minimum with the board behind the camera
        x0 = solve(caps, list(range(len(caps))), K, x0)

    K_in = K
    keep = list(range(len(caps)))
    for _ in range(5):
        x = solve(caps, keep, K_in, x0, a.free_focal, C)
        R, t = Rot.from_rotvec(x[:3]).as_matrix(), x[3:6]
        K = scaled_K(K_in, x[6])
        res = np.array([resid_deg(caps, i, R, t, K) for i in range(len(caps))])
        thr = max(0.3, 3.0 * float(np.median(res[keep])))
        new = [i for i in range(len(caps)) if res[i] <= thr]
        if new == keep or len(new) < 3:
            break
        keep, x0 = new, x

    rng = np.random.default_rng(a.seed)
    ts, angs = [], []
    for _ in range(a.boot):
        pick = list(rng.choice(keep, len(keep), replace=True))
        xb = solve(caps, pick, K_in, x, a.free_focal, C)
        ts.append(xb[3:6])
        angs.append(cb.rot_angle(Rot.from_rotvec(xb[:3]).as_matrix() @ R.T))
    sd_t, sd_ang = np.std(ts, axis=0), float(np.sqrt(np.mean(np.square(angs))))

    eu = cb.euler_zyx(R)
    axis_l = R.T @ np.array([0, 0, 1.0])
    cam_pos = -R.T @ t
    az = math.degrees(math.atan2(axis_l[1], axis_l[0]))
    print(f"{len(keep)} captures kept ({len(caps) - len(keep)} rejected as outliers)\n")
    if a.free_focal:
        print(f"FREE FOCAL: fitted focal scale {x[6]:.4f} -> fx = fy = {K[0, 0]:.1f} px (input {K_in[0, 0]:.1f}); "
              "focal and translation along the axis are partly interchangeable here")
    print("T_cam_from_lidar  (p_cam = R p_lidar + t)  -- from LiDAR markers -> image marker pixels")
    print(np.array2string(R, precision=5, suppress_small=True))
    print(f"t              = [{t[0]:.3f} {t[1]:.3f} {t[2]:.3f}] m   |t| = {np.linalg.norm(t):.3f} m")
    print(f"euler zyx      = [{eu[0]:.2f} {eu[1]:.2f} {eu[2]:.2f}] deg")
    print(f"camera axis    = azimuth {az:.1f} deg, elevation {math.degrees(math.asin(axis_l[2])):.1f} deg in the LiDAR frame")
    print(f"camera position in the LiDAR frame = [{cam_pos[0]:.3f} {cam_pos[1]:.3f} {cam_pos[2]:.3f}] m")
    print(f"bootstrap over captures ({a.boot}): t sd = [{sd_t[0]*100:.1f} {sd_t[1]*100:.1f} {sd_t[2]*100:.1f}] cm, "
          f"rotation sd = {sd_ang:.2f} deg")
    kr = res[keep]
    print(f"marker reprojection (kept): median {np.median(kr):.3f} deg = {np.median(kr)*K[0,0]*math.pi/180:.1f} px, "
          f"max {kr.max():.3f} deg")

    # the old 3D metric, for comparison with calibrate_board.py (uses the camera PnP corners)
    c3 = np.array([np.sqrt(np.mean(np.sum((caps[i]["lidar_corners"] @ R.T + t - caps[i]["cam_corners"]) ** 2, axis=1)))
                   for i in keep])
    print(f"3D corner residual against the camera's own PnP board (old metric): median {np.median(c3)*100:.1f} cm")

    print("\nper capture (sorted by distance): marker error, and the camera-PnP depth error at this extrinsic")
    print("  bearing = board left(-)/right(+) of the optical axis; lateral = reprojection error x range")
    for i in sorted(range(len(caps)), key=lambda i: caps[i]["d"]):
        c = caps[i]
        Lc = (c["lidar_corners"] @ R.T + t).mean(0)
        brg = math.degrees(math.atan2(Lc[0], Lc[2]))
        uv, _ = project(R, t, K, c["X"])
        dx, dy = (uv - c["x"]).mean(0)
        dz = c["cam_corners"].mean(0)[2] - Lc[2]
        print(f"  {c['id']}  d {c['d']:5.2f} m  bearing {brg:+4.0f}  markers {len(c['ids'])}  "
              f"err {res[i]:.3f} deg ({res[i]*math.pi/180*np.linalg.norm(Lc)*100:4.1f} cm lateral)  "
              f"mean dx {dx:+5.1f} dy {dy:+5.1f} px   camera depth - LiDAR depth {dz*100:+5.0f} cm  "
              f"{'kept' if i in keep else 'REJECTED'}")

    if a.debug_dir:
        dbg = Path(a.debug_dir)
        dbg.mkdir(parents=True, exist_ok=True)
        order = sorted(keep, key=lambda i: res[i])
        pick = order[:3] + order[len(order) // 2:len(order) // 2 + 1] + order[-2:] + \
            [i for i in range(len(caps)) if i not in keep]
        for i in dict.fromkeys(pick):
            draw(dbg / f"{caps[i]['id']}_{'kept' if i in keep else 'REJECTED'}.jpg", caps[i], R, t, K)
        print(f"\npictures in {dbg}")

    out = dict(T_cam_from_lidar=np.block([[R, t[:, None]], [np.zeros((1, 3)), 1]]).tolist(),
               R=R.tolist(), t=t.tolist(), euler_zyx_deg=eu.tolist(), camera_axis_azimuth_deg=az,
               camera_position_in_lidar=cam_pos.tolist(), bootstrap_t_sd_m=sd_t.tolist(),
               bootstrap_rot_sd_deg=sd_ang, marker_reproj_median_deg=float(np.median(kr)),
               captures_used=[caps[i]["id"] for i in keep],
               intrinsics=dict(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=a.cx, cy=a.cy),
               free_focal_scale=(float(x[6]) if a.free_focal else None),
               camera_position_fixed=(C.tolist() if C is not None else None),
               method="LiDAR template marker centres -> ArUco centre pixels, robust pooled reprojection",
               frames="LiDAR x fwd,y left,z up -> OpenCV camera of the rectified pinhole image")
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {a.out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--fx", type=float, required=True)
    ap.add_argument("--fy", type=float, required=True)
    ap.add_argument("--cx", type=float, default=1440.0)
    ap.add_argument("--cy", type=float, default=1920.0)
    ap.add_argument("--range-window", type=float, default=0.8)
    ap.add_argument("--min-rings", type=int, default=3)
    ap.add_argument("--min-match", type=float, default=0.75)
    ap.add_argument("--tilt-max", type=float, default=40.0)
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--cam-pos", default=None,
                    help="x,y,z of the camera centre in the LiDAR frame (m); fixes the translation and solves rotation only")
    ap.add_argument("--free-focal", action="store_true",
                    help="also fit one scale factor on fx, fy (diagnostic: does a focal error explain the residual?)")
    ap.add_argument("--cache", default=None, help="pickle of the per-capture detections; reused if it exists")
    ap.add_argument("--debug-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    raise SystemExit(run(ap.parse_args()))


if __name__ == "__main__":
    main()
