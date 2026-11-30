#!/usr/bin/env python3
"""
make_stop_capture.py

Turns a stationary stretch of a recorded run (a LiDAR pcap plus a lens 1 camera
frame) into a capture folder laid out exactly like data_sep22_scaled, so that
project_capture.py and edge_alignment.py work on it unchanged.

What it actually does
    1. Reads the VLP-16 pcap itself (classic .pcap, UDP port 2368, 1206-byte data
       packets) and decodes the packets between --t0 and --t0 + --seconds, counted
       from the first data packet. Several revolutions are merged, which is correct
       only because the vehicle is standing still.
    2. Takes one camera frame (--frame image, or --video plus --video-time),
       rotates it 90 degrees counter-clockwise to portrait the way prep_fastcalib.py
       does (--rotate ccw forces it; the default only rotates a landscape frame; a
       video is read as stored, ignoring any rotation flag in the file), and rectifies it with
       the corrected lens file (lens1_scaled_omni.json) to the same 106 degree
       pinhole (fx = 1085.1, cx = 1440, cy = 1920 at 2880 x 3840). A lower
       resolution frame is fine: it is upsampled, and the geometry stays correct.
    3. Writes data_stop/cam_s<ID>.png and data_stop/cam_s<ID>_pcd/lidar_s<ID>.txt
       (x y z intensity ring).

How it helps the target
    The September scene was mostly foliage, which gave the far-field check nothing
    to hold on to. A street with facades, poles and parked cars gives it real
    silhouettes at 10 to 30 m. Since nothing on the rig has moved, the 22 September
    extrinsic should apply to this run as it is.

The assumption to check: the frame of the cloud
    The September clouds are in a frame with x forward, y left, z up. I map the raw
    VLP-16 output (x right, y forward, azimuth clockwise from the connector side)
    to that with x = y_native, y = -x_native, which is the usual convention. If your
    own decoder uses another one, the picture will be rotated by 90 or 180 degrees.
    --try-yaws scores all 8 candidates (4 rotations, with and without mirroring) on
    the image: mutual information between LiDAR intensity and image brightness over
    thousands of points, plus an edge score, and --contact-sheet writes all 8
    projections into one picture to look at. Use --yaw-deg and --mirror to set the winner.

Usage (from the FAST-Calib folder; needs prep_fastcalib.py, edge_alignment.py)
    python make_stop_capture.py --pcap "<clip>\\lidar_1_clip.pcap" --frame stop1.db3.png ^
        --omni lens1_scaled_omni.json --extrinsic extrinsic_lens1_scaled_w08.json --try-yaws
(PowerShell: one line, or use the backtick.)
    Then, with the right yaw:
    python project_capture.py --data data_stop --extrinsic extrinsic_lens1_scaled_w08.json --fx 1085.1 --fy 1085.1 --cx 1440 --cy 1920 --ids sSTOP --no-board-check --out-dir proj_stop
    python edge_alignment.py  --data data_stop --extrinsic extrinsic_lens1_scaled_w08.json --fx 1085.1 --fy 1085.1 --cx 1440 --cy 1920 --ids sSTOP --min-chain 4

Nothing here has been run on your data.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import cv2
import numpy as np

import prep_fastcalib as prep

ELEV = np.array([-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15], float)


# --------------------------------------------------------------------------
# pcap reading (classic pcap only, no extra packages)
# --------------------------------------------------------------------------
def read_pcap_packets(path, port=2368, t_end=None):
    """Yield (seconds since the first data packet, 1206-byte payload)."""
    with open(path, "rb") as f:
        gh = f.read(24)
        magic = gh[:4]
        if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
            e = "<"
        elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
            e = ">"
        else:
            raise SystemExit("not a classic .pcap file (a pcapng?). Convert it, or tell me.")
        nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        link = struct.unpack(e + "I", gh[20:24])[0]
        l2 = {1: 14, 113: 16}.get(link)
        if l2 is None:
            raise SystemExit(f"unsupported pcap link type {link}")
        t0 = None
        while True:
            hdr = f.read(16)
            if len(hdr) < 16:
                return
            sec, frac, incl, _ = struct.unpack(e + "IIII", hdr)
            data = f.read(incl)
            off = l2
            if link == 1 and data[12:14] == b"\x81\x00":
                off += 4
            if len(data) < off + 28 or data[off] >> 4 != 4 or data[off + 9] != 17:
                continue
            ihl = (data[off] & 0x0F) * 4
            dport = struct.unpack(">H", data[off + ihl + 2:off + ihl + 4])[0]
            payload = data[off + ihl + 8:]
            if dport != port or len(payload) != 1206:
                continue
            t = sec + frac * (1e-9 if nano else 1e-6)
            if t0 is None:
                t0 = t
            if t_end is not None and t - t0 > t_end:
                return
            yield t - t0, payload


# --------------------------------------------------------------------------
# VLP-16 decoding
# --------------------------------------------------------------------------
def decode(payloads):
    """payloads: (N, 1206) uint8, in time order. Returns native-frame points
    (x right, y forward, z up), intensity, ring."""
    arr = np.asarray(payloads, np.uint8)
    n = len(arr)
    raw = arr[:, :1200].reshape(n, 12, 100)
    ok = (raw[:, :, 0] == 0xFF) & (raw[:, :, 1] == 0xEE)
    az = raw[:, :, 2].astype(np.int64) | (raw[:, :, 3].astype(np.int64) << 8)     # centidegrees
    azf = az.reshape(-1)
    d = np.diff(azf) % 36000
    d = np.append(d, d[-1] if len(d) else 0)
    az1 = azf.astype(float)
    az2 = (az1 + d / 2.0) % 36000
    body = raw[:, :, 4:].reshape(n, 12, 32, 3)
    dist = (body[..., 0].astype(np.int64) | (body[..., 1].astype(np.int64) << 8)) * 0.002
    refl = body[..., 2]
    azs = np.empty((n * 12, 32))
    azs[:, :16] = az1[:, None]
    azs[:, 16:] = az2[:, None]
    dist = dist.reshape(n * 12, 32)
    refl = refl.reshape(n * 12, 32)
    okf = np.repeat(ok.reshape(-1)[:, None], 32, 1)
    elev = np.tile(ELEV, 2)[None, :].repeat(n * 12, 0)
    ring = np.tile(((ELEV + 15) / 2).astype(int), 2)[None, :].repeat(n * 12, 0)
    m = okf & (dist > 0.5) & (dist < 100.0)
    a = np.radians(azs[m] / 100.0)
    w = np.radians(elev[m])
    r = dist[m]
    xr, yf, z = r * np.cos(w) * np.sin(a), r * np.cos(w) * np.cos(a), r * np.sin(w)
    return np.c_[xr, yf, z], refl[m].astype(float), ring[m]


def to_rig_frame(P, yaw_deg=0.0, mirror=False):
    """native (x right, y forward) -> x forward, y left; then optional extra yaw and mirror."""
    Q = np.c_[P[:, 1], -P[:, 0], P[:, 2]]
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    Q = np.c_[c * Q[:, 0] - s * Q[:, 1], s * Q[:, 0] + c * Q[:, 1], Q[:, 2]]
    if mirror:
        Q[:, 1] = -Q[:, 1]
    return Q


# --------------------------------------------------------------------------
def rectify_frame(frame, K, D, xi, W, H, fov, rotate="auto"):
    h, w = frame.shape[:2]
    how = "not rotated"
    if rotate == "ccw" or (rotate == "auto" and w > h):      # auto: same as prep_fastcalib.py
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        how = "rotated 90 deg counter-clockwise"
    elif rotate == "cw":
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        how = "rotated 90 deg clockwise"
    print(f"frame read as {w}x{h}: {how}" + (f" -> {frame.shape[1]}x{frame.shape[0]}" if how != "not rotated" else ""))
    h, w = frame.shape[:2]
    s = w / float(W)
    if abs(h / float(H) - s) > 0.01:
        print(f"! frame is {w}x{h}; expected the aspect of {W}x{H}. Continuing with scale {s:.3f}.")
    fx = (W / 2) / math.tan(math.radians(fov) / 2)
    Knew = np.ascontiguousarray([[fx, 0, W / 2.0], [0, fx, H / 2.0], [0, 0, 1.0]], dtype=np.float64)
    m1, m2 = cv2.omnidir.initUndistortRectifyMap(K, D, xi, np.eye(3, dtype=np.float64), Knew, (W, H),
                                                 cv2.CV_32FC1, cv2.omnidir.RECTIFY_PERSPECTIVE)
    rect = cv2.remap(frame, m1 * s, m2 * s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return rect, fx, s


def mutual_information(x, y, bins=24):
    h, _, _ = np.histogram2d(x, y, bins=bins, range=[[0, 255], [0, 255]])
    p = h / max(h.sum(), 1)
    px, py = p.sum(1), p.sum(0)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (px[:, None] * py[None, :])[nz])).sum())


def candidates(mirrors=False):
    """Right-handed frames only by default. The extrinsic was solved with a proper rotation (determinant +1)
    and ordered board corners (left/right matter), which only works if the cloud frame is right-handed, so a
    mirrored frame is excluded. --with-mirror brings the 4 mirrored ones back."""
    return [(yaw, mir) for mir in ((False, True) if mirrors else (False,)) for yaw in (0, 90, 180, 270)]


def try_yaws(cloud_native, rect, ext, fx, cx, cy, sheet=None, mirrors=False):
    """Scores the 8 candidate frames two ways: (1) mutual information between LiDAR intensity and
    image brightness at the projected points (dense, works in foliage too), (2) the edge score.
    Optionally writes a contact sheet of all 8 projections."""
    import edge_alignment as ea
    R, t = np.array(ext["R"], float), np.array(ext["t"], float)
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    soft = cv2.GaussianBlur(gray, (0, 0), 3.0)
    blur = cv2.GaussianBlur(gray, (0, 0), 6.0)
    gx = np.abs(cv2.Sobel(blur.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
    shifts = np.arange(-40, 41, 2, dtype=float)
    rng = np.random.default_rng(0)
    rows, tiles = [], []
    small = cv2.resize(rect, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) if sheet else None
    for yaw, mirror in candidates(mirrors):
        Q = to_rig_frame(cloud_native[0], yaw, mirror)
        r = np.linalg.norm(Q, axis=1)
        sel = (r > 4.0) & (r < 40.0)
        u, v = ea.project(Q[sel], R, t, fx, fx, cx, cy)
        ins = np.isfinite(u) & (u > 20) & (u < W - 20) & (v > 20) & (v < H - 20)
        n_all = int(ins.sum())
        mi = float("nan")
        peak = float("nan")
        far = 170.0                                    # shifted copies must stay inside the image
        ins2 = np.isfinite(u) & (u > far) & (u < W - far) & (v > far) & (v < H - far)
        if int(ins2.sum()) >= 3000:
            idx = np.flatnonzero(ins2)
            if len(idx) > 30000:
                idx = rng.choice(idx, 30000, replace=False)
            inten_sel = cloud_native[1][sel][idx]
            mi = mutual_information(inten_sel, ea.sample(soft, u[idx], v[idx]))
            ring_offsets = [(far * c, far * s_) for c, s_ in
                            [(1, 0), (0.7071, 0.7071), (0, 1), (-0.7071, 0.7071),
                             (-1, 0), (-0.7071, -0.7071), (0, -1), (0.7071, -0.7071)]]
            mis = [mutual_information(inten_sel, ea.sample(soft, u[idx] + dx, v[idx] + dy)) for dx, dy in ring_offsets]
            peak = mi - float(np.mean(mis))
        # near returns (0.5 to 3.5 m) are the rig itself: the bonnet, the frame. In the right frame they must
        # land on the pale blue bonnet that is always at the same place in the image.
        nsel = (r > 0.5) & (r < 3.5)
        un, vn = ea.project(Q[nsel], R, t, fx, fx, cx, cy)
        inn = np.isfinite(un) & (un > 0) & (un < W - 1) & (vn > 0) & (vn < H - 1)
        n_near = int(inn.sum())
        hood = float("nan")
        if n_near >= 50:
            hv = hsv[vn[inn].astype(int), un[inn].astype(int)]
            on = (hv[:, 0] >= 85) & (hv[:, 0] <= 110) & (hv[:, 1] > 45) & (hv[:, 2] > 100)
            hood = float(on.mean())
        cl = np.c_[Q, cloud_native[1], cloud_native[2]]
        E = ea.lidar_edges(cl, 7.0, 35.0, 0.8, min_chain=4)
        ue, ve = ea.project(E, R, t, fx, fx, cx, cy)
        ie = np.isfinite(ue) & (ue > 40) & (ue < W - 40) & (ve > 40) & (ve < H - 40)
        es = float("nan")
        if ie.sum() >= 20:
            S = ea.score_profile(gx, ue[ie], ve[ie], shifts)
            es = float(S.max() / S.mean()) if S.mean() > 0 else float("nan")
        rows.append((yaw, mirror, n_all, mi, peak, n_near, hood))
        if sheet:
            tile = small.copy()
            uu, vv, rr = u[ins] * 0.25, v[ins] * 0.25, r[sel][ins]
            if len(rr):
                order = np.argsort(-rr)
                cols = cv2.applyColorMap((np.clip(rr / 40.0, 0, 1) * 255).astype(np.uint8).reshape(-1, 1),
                                         cv2.COLORMAP_TURBO).reshape(-1, 3)
                for k in order[::2]:
                    cv2.circle(tile, (int(uu[k]), int(vv[k])), 1, tuple(int(c) for c in cols[k]), -1)
            for k in np.flatnonzero(inn)[::2]:
                cv2.circle(tile, (int(un[k] * 0.25), int(vn[k] * 0.25)), 2, (255, 0, 255), -1)
            cv2.putText(tile, f"yaw {yaw}{' mirror' if mirror else ''}", (10, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(tile, f"yaw {yaw}{' mirror' if mirror else ''}", (10, 36), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(tile)
    print("\nframe candidates")
    print("  Two independent tests.")
    print("  (1) 'peak': mutual information between LiDAR intensity and image brightness, minus the average when")
    print("      the projection is moved 170 px in 8 directions. Right frame clearly above zero; wrong ones near zero.")
    print("  (2) 'on bonnet': of the near returns (0.5 to 3.5 m, the rig itself) that fall in the image, the share")
    print("      landing on the pale blue bonnet. In the right frame this should be large; a wrong frame lands near-range")
    print("      returns anywhere else. The sheet draws these points in MAGENTA.")
    print(f"  {'yaw':>4} {'mirror':>7} {'points in image':>16} {'MI (bits)':>10} {'peak (bits)':>12} {'near pts':>9} {'on bonnet':>10}")
    for yaw, mir, n, mi, peak, nn, hd in rows:
        hd_s = f"{hd*100:9.0f}%" if np.isfinite(hd) else "       n/a"
        print(f"  {yaw:4d} {str(mir):>7} {n:16d} {mi:10.3f} {peak:12.3f} {nn:9d} {hd_s}")
    byhood = sorted([r for r in rows if np.isfinite(r[6])], key=lambda r: -r[6])
    if byhood:
        b0 = byhood[0]
        nxt = f"; next best {byhood[1][6]*100:.0f}%" if len(byhood) > 1 else ""
        print(f"  most near returns on the bonnet: --yaw-deg {b0[0]}{' --mirror' if b0[1] else ''}  ({b0[6]*100:.0f}%{nxt})")
    good = sorted([r for r in rows if np.isfinite(r[4])], key=lambda r: -r[4])
    if good:
        b = good[0]
        nxt = f"; next best {good[1][4]:.3f}" if len(good) > 1 else ""
        print(f"  largest MI peak: --yaw-deg {b[0]}{' --mirror' if b[1] else ''}  ({b[4]:.3f} bits{nxt})")
    print("  Believe a frame only if both tests point to it and the contact sheet agrees.")
    if sheet and tiles:
        rows_img = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(sheet), np.vstack(rows_img), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"  contact sheet of all candidates: {sheet}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", required=True, type=Path)
    ap.add_argument("--frame", type=Path, default=None, help="camera frame (png/jpg) from the stationary stretch")
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--video-time", type=float, default=3.0, help="seconds into the video (static stretch)")
    ap.add_argument("--omni", required=True, type=Path, help="the corrected lens json (lens1_scaled_omni.json)")
    ap.add_argument("--extrinsic", default=None)
    ap.add_argument("--port", type=int, default=2368, help="UDP data port: 2368 for LiDAR 1, 2369 for LiDAR 2 in your clips")
    ap.add_argument("--t0", type=float, default=2.0, help="start of the LiDAR window, seconds from the first packet")
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--rotate", choices=["auto", "ccw", "cw", "none"], default="auto",
                    help="auto: rotate 90 deg CCW if the frame is landscape (as prep_fastcalib.py does); "
                         "ccw / cw: force it; none: leave the frame alone")
    ap.add_argument("--fov", type=float, default=106.0)
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--try-yaws", action="store_true")
    ap.add_argument("--with-mirror", action="store_true", help="also test the 4 mirrored (left-handed) frames")
    ap.add_argument("--contact-sheet", type=Path, default=None, help="with --try-yaws: write all 8 projections to one jpg")
    ap.add_argument("--id", default="STOP")
    ap.add_argument("--out", type=Path, default=Path("data_stop"))
    a = ap.parse_args()

    K, D, xi, wh = prep.load_omni(a.omni)
    W, H = wh
    if a.frame is not None:
        frame = cv2.imread(str(a.frame), cv2.IMREAD_COLOR)
    elif a.video is not None:
        cap = cv2.VideoCapture(str(a.video))
        meta = None
        try:                                   # read the frame exactly as stored, so --rotate is the only rotation
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            meta = cap.get(cv2.CAP_PROP_ORIENTATION_META)
        except Exception:
            pass
        print(f"video: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} as stored"
              + (f", rotation metadata in the file: {meta:g} deg (ignored; --rotate decides)" if meta else ""))
        cap.set(cv2.CAP_PROP_POS_MSEC, a.video_time * 1000.0)
        ok, frame = cap.read()
        frame = frame if ok else None
    else:
        raise SystemExit("give --frame or --video")
    if frame is None:
        raise SystemExit("could not read the camera frame")

    print(f"reading {a.pcap} from {a.t0:.1f} s for {a.seconds:.1f} s ...")
    pk = []
    for t, payload in read_pcap_packets(a.pcap, port=a.port, t_end=a.t0 + a.seconds):
        if t >= a.t0:
            pk.append(np.frombuffer(payload, np.uint8))
    if not pk:
        raise SystemExit(f"no LiDAR data packets on UDP port {a.port} in that window "
                         "(LiDAR 2 files use port 2369; pcap_info.py shows the port)")
    Pn, inten, ring = decode(np.array(pk))
    print(f"{len(pk)} packets -> {len(Pn)} points (about {len(pk)/75.4:.1f} revolutions); "
          f"range {np.linalg.norm(Pn,axis=1).min():.1f} to {np.linalg.norm(Pn,axis=1).max():.1f} m")

    rect, fx, s = rectify_frame(frame, K, D, xi, W, H, a.fov, a.rotate)
    print(f"camera frame {frame.shape[1]}x{frame.shape[0]} -> rectified {W}x{H}, fx = fy = {fx:.1f}, cx = {W/2:.0f}, cy = {H/2:.0f}")

    if a.try_yaws:
        if not a.extrinsic:
            raise SystemExit("--try-yaws needs --extrinsic")
        try_yaws((Pn, inten, ring), rect, json.loads(Path(a.extrinsic).read_text()), fx, W / 2.0, H / 2.0, a.contact_sheet, a.with_mirror)

    Q = to_rig_frame(Pn, a.yaw_deg, a.mirror)
    out = a.out
    cid = "s" + a.id
    (out / f"cam_{cid}_pcd").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"cam_{cid}.png"), rect)
    np.savetxt(out / f"cam_{cid}_pcd" / f"lidar_{cid}.txt", np.c_[Q, inten, ring],
               fmt=["%.4f", "%.4f", "%.4f", "%.1f", "%d"])
    print(f"\nwrote {out}/cam_{cid}.png and cam_{cid}_pcd/lidar_{cid}.txt with --yaw-deg {a.yaw_deg:g}"
          f"{' --mirror' if a.mirror else ''}")
    (out / "camera_pinhole.yaml").write_text(
        f"cam_model: Pinhole\ncam_width: {W}\ncam_height: {H}\ncam_fx: {fx}\ncam_fy: {fx}\n"
        f"cam_cx: {W/2.0}\ncam_cy: {H/2.0}\ncam_d0: 0.0\ncam_d1: 0.0\ncam_d2: 0.0\ncam_d3: 0.0\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
