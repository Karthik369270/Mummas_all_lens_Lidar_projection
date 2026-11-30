#!/usr/bin/env python3
"""
patch_aruco_detect.py

Edits calibrate_board.py in place (a backup is written first) so the marker
detector can find small, distant markers.

What goes wrong without it
    OpenCV's ArUco detector throws away any candidate whose perimeter is below
    3% of the image's longer side (minMarkerPerimeterRate = 0.03). On a 3840 px
    image that is about 29 px per marker side, before it even tries to decode.
    A 200 mm marker is about 31 px at 6 m and 24 px at 8 m in your images, so the
    detector drops it. That is what "camera: no markers found" means on most of
    the lens 5 captures.

What the patch does
    The original detector stays, renamed _aruco_detect_default. A new
    _aruco_detect runs it first. Only if it finds fewer than 4 markers does it
    retry with a relaxed size gate (0.008), wider adaptive-threshold windows and,
    if still short, a 2x upscaled image. Corners are mapped back to the original
    pixel scale. Captures that already worked are untouched.

Limit
    This removes the software gate, not the physical one. A marker needs about
    3 pixels per module (8 modules across) in the raw image to decode. With your
    lens that is roughly 8 to 9 m. Beyond that no setting helps, and the fix is
    to shoot closer.

Usage (from the FAST-Calib folder)
    python patch_aruco_detect.py
    python patch_aruco_detect.py --file calibrate_board.py
Then rerun, for example:
    python calibrate_board.py --data data_lens5

Nothing here has been run on your data.
"""

import argparse
import re
import shutil
from pathlib import Path

NEW_FUNC = '''def _aruco_detect(gray):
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


'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="calibrate_board.py")
    a = ap.parse_args()
    path = Path(a.file)
    src = path.read_text(encoding="utf-8")
    if "_aruco_detect_default" in src:
        print("already patched, nothing to do")
        return 0
    if "def _aruco_detect(gray):" not in src:
        raise SystemExit("could not find 'def _aruco_detect(gray):' in " + str(path))
    m = re.search(r"\ndef _centre\(c\):", src)
    if not m:
        raise SystemExit("could not find 'def _centre(c):' to insert before")
    shutil.copy(path, str(path) + ".bak")
    out = src.replace("def _aruco_detect(gray):", "def _aruco_detect_default(gray):", 1)
    m = re.search(r"\ndef _centre\(c\):", out)
    out = out[:m.start() + 1] + NEW_FUNC + out[m.start() + 1:]
    path.write_text(out, encoding="utf-8")
    print(f"patched {path}  (backup: {path}.bak)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
