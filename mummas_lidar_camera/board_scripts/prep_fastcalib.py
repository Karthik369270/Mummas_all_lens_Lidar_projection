#!/usr/bin/env python3
"""
prep_fastcalib.py

Turn a MUMMAS board-capture folder into FAST-Calib input.

For each capture pair in the source folder:

    cam_s<ts>.jpg      fisheye image
    lidar_s<ts>.npz    decoded point cloud

it produces, in the FAST-Calib data directory:

    cam_s<ts>.png                          rectified pinhole
    cam_s<ts>_pcd/lidar_s<ts>.txt          point cloud as text
    camera_pinhole.yaml                    matching pinhole intrinsics

Run with --inspect first. That reads FAST-Calib's own sample point cloud and
reports its column layout, so the conversion matches their format rather
than assuming one.

Usage:

    python prep_fastcalib.py --inspect --fastcalib .

    python prep_fastcalib.py --fastcalib . \
        --src   ".../session_20260714_080645/L1_lens1/raw" \
        --omni  ".../FINAL_Intrinsics/lens1_calibration_omni.json" \
        --fov 88 --limit 1

NOTE (changed from the original file): --fastcalib may point at any folder. If it holds no FAST-Calib sample
cloud (data/**/lidar_*.txt) the script falls back to 5 columns, x y z intensity ring, whitespace-separated.

ORIENTATION: image orientation varies capture to capture within a single
folder - in L1_lens1 on 14 July, 2 of 15 are portrait 2880x3840 and the
rest landscape 3840x2880. Each image is therefore checked and rotated
individually against the calibration's own image_size. There is no global
--rotate flag, because no single value is correct for a folder.

The rotation direction for a transposed image is a guess the script cannot
verify from size alone. After a batch, open one originally-portrait and one
originally-landscape output and confirm the scene is the same way up in
both. Use --flip if the landscape ones come out upside down.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Inspect FAST-Calib's own sample data to learn the expected point format
# --------------------------------------------------------------------------

def inspect_reference(fastcalib_root: Path):
    data = fastcalib_root / "data"
    samples = sorted(data.rglob("lidar_*.txt"))
    if not samples:
        print(f"! no sample lidar_*.txt under {data}")
        return None

    s = samples[0]
    lines = s.read_text(errors="replace").splitlines()
    print(f"\n[reference] {s.relative_to(fastcalib_root)}")
    print(f"[reference] {len(lines)} lines")
    print("[reference] first 5 lines:")
    for l in lines[:5]:
        print("   ", l)

    body = [l for l in lines if l.strip() and not l.lstrip().startswith(("#", "/"))]
    if not body:
        print("! no data lines found")
        return None

    delim = "," if "," in body[0] else None
    cols = len(re.split(r"[,\s]+", body[0].strip()))
    print(f"[reference] {cols} columns, delimiter: "
          f"{'comma' if delim else 'whitespace'}")

    vals = np.array([[float(x) for x in re.split(r"[,\s]+", l.strip())]
                     for l in body[:2000]])
    for i in range(cols):
        print(f"   col {i}: {vals[:, i].min():10.3f} .. {vals[:, i].max():10.3f}")
    print("[reference] note their sample spans only a few metres - it is")
    print("[reference] pre-cropped around the board. Pass the full cloud and")
    print("[reference] set the ROI via --crop_min_xyz/--crop_max_xyz on main.py.")
    return {"columns": cols, "delimiter": delim}


# --------------------------------------------------------------------------
# Intrinsics
# --------------------------------------------------------------------------

def load_omni(path: Path):
    """
    Load omni intrinsics with the exact array layout cv2.omnidir wants.

    The bindings are strict: K contiguous float64 (3,3), D contiguous
    float64 (1,4), xi float64 (1,1). Passing xi as a flat (1,) array makes
    the overload fail to resolve, and the error surfaces as
    'module cv2.omnidir has no attribute undistortImage', which points
    nowhere near the real cause.
    """
    d = json.load(open(path))

    K = np.ascontiguousarray(d.get("K", d.get("camera_matrix")), dtype=np.float64)

    dist = np.ravel(np.asarray(d.get("D", d.get("dist_coeffs", [0, 0, 0, 0])),
                               dtype=np.float64))
    if dist.size < 4:
        dist = np.concatenate([dist, np.zeros(4 - dist.size)])
    D = np.ascontiguousarray(dist[:4].reshape(1, 4))

    if "xi" not in d:
        raise KeyError("omni intrinsics must contain 'xi'")
    xi = np.array([[float(d["xi"])]], dtype=np.float64)

    sz = d.get("image_size")
    if isinstance(sz, dict):
        wh = (int(sz["w"]), int(sz["h"]))
    elif isinstance(sz, (list, tuple)):
        wh = (int(sz[0]), int(sz[1]))
    else:
        wh = None

    return K, D, xi, wh


def orient(img, target_wh, flip=False):
    """
    Bring one image into the calibration's orientation.

    Returns (image, note) or (None, reason). Size alone cannot tell you
    which way a transposed image should rotate, so the direction is a
    choice - see the module docstring.
    """
    W, H = target_wh
    h, w = img.shape[:2]

    if (w, h) == (W, H):
        return img, "as-is"

    if (h, w) == (W, H):
        rot = (cv2.ROTATE_90_CLOCKWISE if flip
               else cv2.ROTATE_90_COUNTERCLOCKWISE)
        out = cv2.rotate(img, rot)
        if out.shape[:2] != (H, W):
            return None, f"rotation gave {out.shape[1]}x{out.shape[0]}"
        return out, "rotated cw" if flip else "rotated ccw"

    return None, f"{w}x{h} is neither {W}x{H} nor its transpose"


# --------------------------------------------------------------------------
# Point cloud conversion
# --------------------------------------------------------------------------

def npz_to_txt(npz_path: Path, out_path: Path, columns: int, delimiter,
               min_distance=0.1):
    """
    Write a decoded npz as FAST-Calib's text format.

    Zero and near-zero distance returns are dropped. These are 'no echo'
    readings, not measurements at the origin, and leaving them in puts a
    dense cluster at (0,0,0) that can capture a plane fit.
    """
    d = np.load(npz_path)
    xyz = np.asarray(d["xyz_m"], dtype=np.float64)
    n0 = len(xyz)

    inten = (np.asarray(d["intensity"], dtype=np.float64)
             if "intensity" in d.files else np.zeros(n0))
    ring = (np.asarray(d["ring"], dtype=np.float64)
            if "ring" in d.files else np.zeros(n0))

    if "distance_m" in d.files:
        keep = np.asarray(d["distance_m"]) > min_distance
    else:
        keep = np.linalg.norm(xyz, axis=1) > min_distance
    xyz, inten, ring = xyz[keep], inten[keep], ring[keep]

    if columns >= 5:
        arr = np.c_[xyz, inten, ring]
    elif columns == 4:
        arr = np.c_[xyz, inten]
    else:
        arr = xyz

    sep = "," if delimiter == "," else " "
    np.savetxt(out_path, arr[:, :columns], fmt="%.6f", delimiter=sep)
    return len(arr), n0 - len(arr)


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fastcalib", required=True, type=Path)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--src", type=Path)
    ap.add_argument("--omni", type=Path)
    ap.add_argument("--fov", type=float, default=88.0,
                    help="target horizontal field of view, degrees")
    ap.add_argument("--flip", action="store_true",
                    help="rotate transposed images clockwise instead of ccw")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--outdir", default="data_mummas")
    args = ap.parse_args()

    ref = inspect_reference(args.fastcalib)
    if args.inspect:
        return 0
    if not (args.src and args.omni):
        raise SystemExit("--src and --omni are required unless --inspect")
    if ref is None:
        # CHANGED from the original: FAST-Calib's sample cloud is no longer required. The capture tool's own
        # layout is 5 whitespace-separated columns: x y z intensity ring (what calibrate_board.py reads).
        print("[note] no FAST-Calib sample cloud found; writing the capture tool's layout: x y z intensity ring")
        ref = {"columns": 5, "delimiter": None}

    # ---- pair up captures ------------------------------------------------
    cams, lids = {}, {}
    for p in args.src.iterdir():
        m = re.match(r"cam_(s\d+)\.(jpg|jpeg|png)$", p.name, re.I)
        if m:
            cams[m.group(1)] = p
        m = re.match(r"lidar_(s\d+)\.npz$", p.name, re.I)
        if m:
            lids[m.group(1)] = p

    keys = sorted(set(cams) & set(lids))
    print(f"\n[pairs] {len(cams)} images, {len(lids)} clouds, {len(keys)} matched")
    if not keys:
        raise SystemExit("no cam_/lidar_ pairs found - check --src")
    if args.limit:
        keys = keys[:args.limit]

    # ---- intrinsics ------------------------------------------------------
    K, D, xi, calib_wh = load_omni(args.omni)
    print(f"[omni] fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} "
          f"cy={K[1,2]:.1f} xi={xi[0,0]:.4f}")
    print(f"[omni] D={D.ravel()}")

    if calib_wh is None:
        raise SystemExit("omni JSON has no image_size; cannot validate orientation")
    W, H = calib_wh
    print(f"[image] target {W}x{H}, from the calibration")

    fx = (W / 2) / np.tan(np.radians(args.fov) / 2)
    Knew = np.ascontiguousarray(
        [[fx, 0.0, W / 2.0], [0.0, fx, H / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64)
    fov_v = 2 * np.degrees(np.arctan((H / 2) / fx))
    fov_d = 2 * np.degrees(np.arctan(np.hypot(W / 2, H / 2) / fx))
    print(f"[pinhole] fx=fy={fx:.1f} cx={W/2:.1f} cy={H/2:.1f}")
    print(f"[pinhole] FOV {args.fov:.1f} h / {fov_v:.1f} v / {fov_d:.1f} diag")
    if fov_d > 120:
        print("[pinhole] ! wide diagonal - corners stretched, markers near")
        print("[pinhole]   the edge may fail detection. Try a smaller --fov.")

    # ---- output ----------------------------------------------------------
    out = args.fastcalib / args.outdir
    out.mkdir(parents=True, exist_ok=True)

    # Width and height in the correct order. FAST-Calib's own
    # camera_pinhole.yaml has these swapped (3840x2160 declared against a
    # principal point of 1080,1920), so do not copy that file as a template.
    (out / "camera_pinhole.yaml").write_text(
        "cam_model: Pinhole\n"
        f"cam_width: {W}\n"
        f"cam_height: {H}\n"
        f"cam_fx: {fx}\n"
        f"cam_fy: {fx}\n"
        f"cam_cx: {W / 2.0}\n"
        f"cam_cy: {H / 2.0}\n"
        "cam_d0: 0.0\ncam_d1: 0.0\ncam_d2: 0.0\ncam_d3: 0.0\n"
    )
    print(f"[write] {out / 'camera_pinhole.yaml'}")

    # Rectification map, built once. initUndistortRectifyMap is absent from
    # some OpenCV builds even where cv2.omnidir exists, so fall back to
    # per-image undistortImage if it is missing.
    use_map = hasattr(cv2.omnidir, "initUndistortRectifyMap")
    if use_map:
        map1, map2 = cv2.omnidir.initUndistortRectifyMap(
            K, D, xi, np.eye(3, dtype=np.float64), Knew, (W, H),
            cv2.CV_32FC1, cv2.omnidir.RECTIFY_PERSPECTIVE)
    else:
        print("[note] initUndistortRectifyMap unavailable, using undistortImage")

    done, skipped, dropped_total = 0, [], 0
    orient_counts = {}

    for k in keys:
        img = cv2.imread(str(cams[k]), cv2.IMREAD_COLOR)
        if img is None:
            skipped.append((k, "unreadable"))
            continue

        img, note = orient(img, (W, H), flip=args.flip)
        if img is None:
            skipped.append((k, note))
            continue
        orient_counts[note] = orient_counts.get(note, 0) + 1

        if use_map:
            rect = cv2.remap(img, map1, map2, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT)
        else:
            rect = cv2.omnidir.undistortImage(
                img, K, D, xi, cv2.omnidir.RECTIFY_PERSPECTIVE,
                Knew=Knew, new_size=(W, H))
            if rect.dtype != np.uint8:
                rect = np.clip(rect, 0, 255).astype(np.uint8)

        cv2.imwrite(str(out / f"cam_{k}.png"), rect)

        pcd_dir = out / f"cam_{k}_pcd"
        pcd_dir.mkdir(exist_ok=True)
        n, drop = npz_to_txt(lids[k], pcd_dir / f"lidar_{k}.txt",
                             ref["columns"], ref["delimiter"])
        dropped_total += drop
        done += 1
        print(f"  {k}: {note:12s} image + {n} points ({drop} invalid)")

    print(f"\n[done] {done} of {len(keys)} captures -> {out}")
    print(f"       orientations: {orient_counts}")
    if dropped_total:
        print(f"       {dropped_total} no-echo returns dropped")
    if skipped:
        print(f"       {len(skipped)} skipped:")
        for k, why in skipped:
            print(f"         {k}: {why}")

    if len(orient_counts) > 1:
        print("\n! This folder held images in more than one orientation, so")
        print("  some were rotated and some were not. Open one of each and")
        print("  confirm the scene is the same way up in both. If the rotated")
        print("  ones are upside down, re-run with --flip.")

    print("\nCheck one rectified PNG before running FAST-Calib:")
    print("  - straight edges in the world are straight in the image")
    print("  - all four ArUco markers complete and square")
    print("  - the board away from the stretched corners")
    print("\nThen set the region of interest on main.py to bracket the board.")
    print("For L1_lens1 on 14 July the board sits near x 2.8-3.4 m:")
    print('  --crop_min_xyz "1.7,-0.4,-1.4"  --crop_max_xyz "4.2,2.4,0.9"')
    print("\nA low reported RMSE will not tell you the extrinsic is correct.")
    print("This session has the board in two poses only. Validate by")
    print("projecting a full revolution and checking that points land on")
    print("objects at 10-15 m, not just on the board at 3 m.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())