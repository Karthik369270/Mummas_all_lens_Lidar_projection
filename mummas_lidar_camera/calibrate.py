"""mummas-calibrate: LiDAR 1 -> one Insta360 Pro 2 lens, from static board captures.

Runs the project's board scripts (mummas_lidar_camera/board_scripts, unchanged) in the order used for
lenses 2 to 6 (Sept and Nov 2026):

  1. prep_fastcalib.py      rectify with the ORIGINAL lens file at 120 deg (wide enough for detection)
  2. sweep_focal_v2.py      ArUco + LiDAR board detection per capture (cached)
  3. focal_scale_test.py    scale check: camera board distance vs LiDAR range -> lambda
  4. scale_omni.py          scaled lens file (fx, fy x lambda; xi, centre, distortion unchanged)
  5. prep_fastcalib.py      rectify with the scaled file, fov = 2 atan(tan 60 deg / lambda)
  6. solve_markers_pnp.py   rotation from marker centres, camera position fixed (--cam-pos)
  7. lens_radial_fit.py     edge term c (1 + a theta^2) and the rotation refitted for raw fisheye frames

Input folder: cam_s<id>.jpg (stored 3840 x 2880 fisheye) + lidar_s<id>.npz (xyz_m) pairs from ONE session.
Outputs in --out-dir: lensN_scaled_lam<l>_omni.json, extrinsic_L1_lensN_rectified.json,
extrinsic_L1_lensN_fisheye.json, rectified_pinhole.yaml, debug pictures, logs/, SUMMARY.md.
The extrinsic convention is p_cam = R @ p_lidar + t (LiDAR x fwd, y left, z up; camera OpenCV axes).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
SCRIPTS = PKG / "board_scripts"
REPO = PKG.parent
PHOTO_POS = "0.035,0.461,0.225"


def run(name, args, log, cwd=SCRIPTS):
    cmd = [sys.executable, str(SCRIPTS / name)] + [str(x) for x in args]
    print(f"\n>> {name} " + " ".join(str(x) for x in args), flush=True)
    tic = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        fh.write("# " + " ".join(cmd) + "\n")
        fh.flush()
        r = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
    txt = Path(log).read_text(encoding="utf-8", errors="replace")
    tail = "\n".join(l for l in txt.splitlines()[-8:] if l.strip())
    print(tail)
    print(f"   ({time.time() - tic:.0f} s, log {log})")
    if r.returncode != 0:
        raise SystemExit(f"{name} failed (exit {r.returncode}); see {log}")
    return txt


def check_session(raw, allow_mixed):
    ids = sorted(int(m.group(1)) for p in glob.glob(str(Path(raw) / "cam_s*.jpg"))
                 if (m := re.search(r"cam_s(\d+)\.jpg$", p)))
    if not ids:
        raise SystemExit(f"no cam_s*.jpg in {raw}")
    clouds = len(glob.glob(str(Path(raw) / "lidar_s*.npz")))
    span_h = (ids[-1] - ids[0]) / 3.6e6
    print(f"[input] {len(ids)} images, {clouds} LiDAR clouds, capture ids span {span_h:.2f} h")
    if span_h > 24 and not allow_mixed:
        raise SystemExit("captures span more than a day: probably two sessions in one folder (a mixed folder once gave a "
                         "convincing but wrong result). Split them, or pass --allow-mixed.")
    return ids


def crop_azimuth(src, dst, lo, hi):
    """Copy a prepared data folder keeping only LiDAR points with azimuth in [lo, hi] deg (wraps through 180)."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for y in src.glob("*.yaml"):
        shutil.copy(y, dst)
    for p in src.glob("cam_s*.png"):
        b = p.stem
        shutil.copy(p, dst)
        (dst / f"{b}_pcd").mkdir(exist_ok=True)
        for t in (src / f"{b}_pcd").glob("*.txt"):
            A = np.loadtxt(t, ndmin=2)
            az = np.degrees(np.arctan2(A[:, 1], A[:, 0])) % 360
            keep = ((az >= lo % 360) & (az <= hi % 360)) if lo % 360 <= hi % 360 else ((az >= lo % 360) | (az <= hi % 360))
            np.savetxt(dst / f"{b}_pcd" / t.name, A[keep], fmt="%.6f")
    return dst


def yaml_fx(folder):
    for line in (Path(folder) / "camera_pinhole.yaml").read_text().splitlines():
        if line.startswith("cam_fx"):
            return float(line.split(":")[1])
    raise SystemExit(f"no cam_fx in {folder}/camera_pinhole.yaml")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mummas-calibrate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder with cam_s*.jpg + lidar_s*.npz of one lens, one session")
    ap.add_argument("--lens", type=int, required=True, choices=range(1, 7))
    ap.add_argument("--omni", default=None, help="ORIGINAL lens file (default intrinsics_original/lensN_calibration_omni.json)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cam-pos", default=PHOTO_POS,
                    help=f"camera position in the LiDAR 1 frame, m (default {PHOTO_POS}, measured from photos)")
    ap.add_argument("--lam", type=float, default=None, help="skip the scale check and use this focal scale")
    ap.add_argument("--lmin", type=float, default=0.80)
    ap.add_argument("--lmax", type=float, default=1.50)
    ap.add_argument("--lidar-az", default=None,
                    help="keep only LiDAR azimuths lo:hi deg (LiDAR x=0, left +), e.g. 110:250 for a board behind the "
                         "vehicle, when the board search locks onto another flat object")
    ap.add_argument("--tilt-max", type=float, default=40.0)
    ap.add_argument("--min-rings", type=int, default=None)
    ap.add_argument("--edge", default="fit", help="edge term: 'fit', a fixed value of a (e.g. -0.075), or 'none'")
    ap.add_argument("--allow-mixed", action="store_true")
    a = ap.parse_args(argv)

    raw = Path(a.raw).resolve()
    out = Path(a.out_dir).resolve()
    work, logs = out / "work", out / "logs"
    for d in (work, logs):
        d.mkdir(parents=True, exist_ok=True)
    n = a.lens
    omni = Path(a.omni).resolve() if a.omni else REPO / "intrinsics_original" / f"lens{n}_calibration_omni.json"
    if not omni.exists():
        raise SystemExit(f"lens file not found: {omni}")
    ids = check_session(raw, a.allow_mixed)
    lo_hi = [float(x) for x in a.lidar_az.split(":")] if a.lidar_az else None
    rings = ["--min-rings", a.min_rings] if a.min_rings else []

    # 1-3 scale check with the original lens file
    lam = a.lam
    if lam is None:
        d0 = work / "data_fov120"
        run("prep_fastcalib.py", ["--fastcalib", SCRIPTS, "--src", raw, "--omni", omni, "--fov", 120, "--outdir", d0],
            logs / "1_prep_fov120.txt")
        if lo_hi:
            d0 = crop_azimuth(d0, work / "data_fov120_az", *lo_hi)
        F = 1440 / math.tan(math.radians(60))
        run("sweep_focal_v2.py", ["--data", d0, "--fx", F, "--fy", F, "--cx", 1440, "--cy", 1920, "--tilt-max", a.tilt_max,
                                  "--cache", work / "sweep_cache.pkl"] + rings, logs / "2_sweep_focal.txt")
        txt = run("focal_scale_test.py", ["--src", raw, "--omni", omni, "--cache", work / "sweep_cache.pkl",
                                          f"--cam-pos={a.cam_pos}", "--fov", 120, "--lmin", a.lmin, "--lmax", a.lmax],
                  logs / "3_focal_scale.txt")
        m = re.search(r"lambda\* = ([\d.]+)", txt)
        if not m:
            raise SystemExit("focal_scale_test found no lambda (camera/LiDAR ratio never crosses 1 in "
                             f"[{a.lmin}, {a.lmax}]); widen --lmin/--lmax or check the captures. Log: {logs / '3_focal_scale.txt'}")
        lam = round(float(m.group(1)), 3)
        print(f"\n[scale] lambda = {lam}")

    # 4-5 scaled lens file, rectification
    scaled = out / f"lens{n}_scaled_lam{lam}_omni.json"
    run("scale_omni.py", ["--omni", omni, "--lam", lam, "--out", scaled], logs / "4_scale_omni.txt")
    fov = round(2 * math.degrees(math.atan(math.tan(math.radians(60)) / lam)), 2)
    d1 = work / f"data_scaled_fov{fov}"
    run("prep_fastcalib.py", ["--fastcalib", SCRIPTS, "--src", raw, "--omni", scaled, "--fov", fov, "--outdir", d1],
        logs / "5_prep_scaled.txt")
    shutil.copy(d1 / "camera_pinhole.yaml", out / f"rectified_pinhole_fov{fov}.yaml")
    if lo_hi:
        d1 = crop_azimuth(d1, work / f"data_scaled_fov{fov}_az", *lo_hi)
    fx = yaml_fx(d1)

    # 6 rotation solve
    rect = out / f"extrinsic_L1_lens{n}_rectified.json"
    run("solve_markers_pnp.py", [f"--cam-pos={a.cam_pos}", "--data", d1, "--fx", fx, "--fy", fx, "--tilt-max", a.tilt_max,
                                 "--cache", work / "mpnp_cache.pkl", "--debug-dir", out / "debug_overlays", "--out", rect] + rings,
        logs / "6_solve_markers_pnp.txt")
    E = json.loads(rect.read_text())

    # 7 edge term for raw fisheye frames
    fish = None
    if a.edge != "none":
        jpg = sorted(raw.glob("cam_s*.jpg"))[min(4, len(ids) - 1)]
        extra = [] if a.edge == "fit" else ["--fix-a", float(a.edge)]
        run("lens_radial_fit.py", ["--cache", work / "mpnp_cache.pkl", "--omni", scaled, "--fx", fx,
                                   f"--cam-pos={a.cam_pos}", "--use", rect, "--jpg", jpg, "--out", work / "radial.json"] + extra,
            logs / "7_lens_radial_fit.txt")
        Rf = json.loads((work / "radial.json").read_text())
        key = "a fitted" if a.edge == "fit" else next(k for k in Rf if k.startswith("a fixed"))
        m = Rf[key]
        fish = out / f"extrinsic_L1_lens{n}_fisheye.json"
        fish.write_text(json.dumps(dict(
            R=m["R"], t=m["t"], camera_position_in_lidar=[float(x) for x in a.cam_pos.split(",")],
            lens=dict(omni=scaled.name, radial_a=m["a"], radial_b=m.get("b", 0.0), focal_scale_c=m.get("c", 1.0),
                      model="Mei model of the scaled file with m multiplied by c*(1 + a theta^2 + b theta^4)", fit=key),
            marker_error_median_px_raw_fisheye=m.get("median_px"), captures=Rf.get("captures"),
            frames="LiDAR x fwd,y left,z up -> OpenCV camera (same axes as the omni/fisheye camera)",
            note="rotation refitted with the edge term; camera position fixed"), indent=2))

    # summary
    R = np.array(E["R"])
    ax = R.T @ np.array([0, 0, 1.0])
    s = [f"# LiDAR 1 -> lens {n}", "", f"Input: `{raw}` ({len(ids)} captures)", "",
         "| item | value |", "|---|---|",
         f"| focal scale lambda | {lam} {'(given)' if a.lam else '(measured: camera board distance = LiDAR range)'} |",
         f"| rectification | pinhole fx = fy = {fx:.1f}, cx 1440, cy 1920, fov {fov} deg |",
         f"| captures used | {len(E.get('captures_used', []))} |",
         f"| marker error (median) | {E.get('marker_reproj_median_deg', float('nan')):.2f} deg |",
         f"| rotation SD (bootstrap) | {E.get('bootstrap_rot_sd_deg', float('nan')):.2f} deg |",
         f"| lens axis azimuth / elevation | {math.degrees(math.atan2(ax[1], ax[0])):+.1f} / {math.degrees(math.asin(ax[2])):+.1f} deg |",
         f"| camera position (fixed) | {a.cam_pos} m |"]
    if fish:
        F_ = json.loads(fish.read_text())
        s.append(f"| edge term | a {F_['lens']['radial_a']:+.3f}, c {F_['lens']['focal_scale_c']:.3f} ({F_['lens']['fit']}); "
                 f"median {F_['marker_error_median_px_raw_fisheye']:.1f} px in the raw frame |")
    s += ["", "Files: `extrinsic_L1_lensN_rectified.json` for the rectified pinhole image; `extrinsic_L1_lensN_fisheye.json` for raw "
          "fisheye frames (use with `mummas-project lens --extrinsic ...`). Board overlays in `debug_overlays/`.", "",
          "Not checked by this command: a street scene at 10-20 m (run `mummas-project lens ... --at` on a street clip), "
          "pitch, and the lens edge beyond the angles the boards reached. A low residual alone does not prove the extrinsic."]
    (out / "SUMMARY.md").write_text("\n".join(s) + "\n", encoding="utf-8")
    print("\n" + "\n".join(s))


if __name__ == "__main__":
    main()
