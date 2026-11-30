"""
Run project_video.py (unchanged) with the radial lens correction from lens_radial_fit.py.

project_video.py projects with the Mei model of the --omni file. This wrapper replaces only
its projection function: the Mei normalised point m is multiplied by c*(1 + a theta^2 + b theta^4),
with a, b, c read from the "lens" block of the --extrinsic JSON (results/extrinsic_L1_lensN_radial.json).
Everything else (pcap decoding, lag, rotation, drawing) is project_video.py's own code.

Usage: exactly as project_video.py, plus --pv-dir (the folder that holds project_video.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lens_radial_fit as lrf  # noqa: E402


def main():
    argv = sys.argv[1:]
    i = argv.index("--pv-dir")
    pv_dir = argv[i + 1]
    del argv[i:i + 2]
    sys.path.insert(0, pv_dir)
    import project_video as pv
    ext = json.loads(Path(argv[argv.index("--extrinsic") + 1]).read_text())
    L = ext["lens"]
    a, b, c = L["radial_a"], L.get("radial_b", 0.0), L.get("focal_scale_c", 1.0)
    print(f"radial lens correction: a {a:+.4f}  b {b:+.4f}  c {c:.4f}")

    def project(P_rig, R, t, K, D, xi, w, h, max_ang=100.0):
        Pc = P_rig @ R.T + t
        rr = np.linalg.norm(Pc, axis=1)
        ang = np.degrees(np.arccos(np.clip(Pc[:, 2] / np.maximum(rr, 1e-9), -1, 1)))
        ok = ang < max_ang
        if ok.sum() == 0:
            return np.zeros((0, 2)), np.zeros(0), ok
        uv, _ = lrf.mei(Pc[ok], K, np.asarray(D).ravel(), xi, a, b, c)
        inside = np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        idx = np.flatnonzero(ok)
        keep = np.zeros(len(P_rig), bool)
        keep[idx[inside]] = True
        return uv[inside], rr[ok][inside], keep

    pv.project = project
    sys.argv = [sys.argv[0]] + argv
    pv.main()


if __name__ == "__main__":
    main()
