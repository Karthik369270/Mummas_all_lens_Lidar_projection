#!/usr/bin/env python3
"""
scale_omni.py

Writes a copy of a lens calibration (*_calibration_omni.json) with fx and fy
multiplied by a factor. xi, the principal point, D and everything else are left
as calibrated. The original file is not touched.

What it actually does
    focal_scale_test.py found the factor by which each lens's calibrated focal
    length would have to be scaled for the camera's board distance to equal the
    LiDAR range: 1.304 for lens 1 (central focal 1229 px) and 1.168 for lens 5
    (1187 px). This writes the lens JSON with that factor applied, so
    prep_fastcalib.py can rectify the raw images with the corrected lens model.

How it helps the target
    It is the test of whether that correction really repairs the extrinsic. With the
    corrected lens, the pooled solve in calibrate_board.py should stop showing the
    18.7 cm disagreement, and the camera position it solves for should move toward
    the drawing's (-0.06, +0.49, +0.04) m. If not, the focal scale is not the whole
    story.

Usage
    python scale_omni.py --omni "F:\\...\\FINAL_Intrinsics\\lens1_calibration_omni.json" --lam 1.304 --out lens1_scaled_omni.json
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omni", required=True, type=Path)
    ap.add_argument("--lam", required=True, type=float)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    d = json.loads(a.omni.read_text())
    fx0, fy0 = d["K"][0][0], d["K"][1][1]
    d["K"][0][0] = fx0 * a.lam
    d["K"][1][1] = fy0 * a.lam
    d["scaled_from"] = str(a.omni)
    d["focal_scale_applied"] = a.lam
    a.out.write_text(json.dumps(d, indent=2))
    xi = d["xi"]
    print(f"fx {fx0:.1f} -> {d['K'][0][0]:.1f}   fy {fy0:.1f} -> {d['K'][1][1]:.1f}   xi {xi:.4f} unchanged")
    print(f"central focal {0.5*(fx0+fy0)/(1+xi):.0f} -> {0.5*(d['K'][0][0]+d['K'][1][1])/(1+xi):.0f} px")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
