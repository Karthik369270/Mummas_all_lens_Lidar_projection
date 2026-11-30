"""mummas-project: draw LiDAR 1 on the camera.

  mummas-project lens      --video V --pcap P --lens N --lag L [--at 10] [--out o.mp4]
  mummas-project stitched  --run-dir RUN --pcap P --lag L [--mark-blind] [--workers 4] [--out o.mp4]
  mummas-project lag       --run-dir RUN --pcap P          (measure the LiDAR-camera lag of a run)
  mummas-project sync      --run-dir RUN                   (measure the frame offsets between the six lenses)

Time convention everywhere: lidar_time = video_time + lag (LiDAR time from the first data packet of the pcap,
video time from the first frame of the lens 1 video). Lag and lens offsets belong to one run: measure them with
`lag` and `sync` for every new run.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import lens as lensmod
from . import lidar
from . import stitch as st


# ------------------------------------------------------------------ video output
class VideoOut:
    def __init__(self, path, w, h, fps):
        self.ff = None
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", f"{fps:.5f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                   "-pix_fmt", "yuv420p", str(path)]
            self.ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            print("[video] ffmpeg not on PATH: writing with OpenCV (mp4v, larger files)")
            self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, img):
        if self.ff:
            self.ff.stdin.write(np.ascontiguousarray(img).tobytes())
        else:
            self.vw.write(img)

    def close(self):
        if self.ff:
            self.ff.stdin.close()
            self.ff.wait()
        else:
            self.vw.release()


def lag_at(tv, lag0, rate):
    """lag for video time tv when lag(t_L) = lag0 + rate * t_L and t_L = tv + lag."""
    return (lag0 + rate * tv) / (1.0 - rate)


def parse_list(s, typ=float, n=None):
    v = [typ(x) for x in str(s).split(",") if x.strip() != ""]
    if n is not None and len(v) != n:
        raise SystemExit(f"expected {n} comma-separated values, got {s!r}")
    return v


# ------------------------------------------------------------------ lens
def cmd_lens(a):
    L = lensmod.load_lens(a.lens, a.calib_dir, a.variant, a.extrinsic, a.omni)
    print(f"[lens {a.lens}] extrinsic {L['extrinsic']}\n[lens {a.lens}] lens file {L['omni']}  edge a {L['a']:+.3f}  c {L['c']:.3f}")
    revs = lidar.load(a.pcap, expect=a.lidar_ip)
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scale = a.out_height / 3840.0
    W, H = int(round(2880 * scale)) // 2 * 2, int(round(3840 * scale)) // 2 * 2

    def render(fr, tv):
        img = lensmod.upright(fr)
        lag = lag_at(tv, a.lag, a.lag_rate)
        i, dt = lidar.pick_rev(revs, tv + lag)
        P = revs[i]["P"].astype(float)
        u, v, r, _ = lensmod.project(L, P, a.max_theta)
        keep = r > a.min_range
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        n = lensmod.draw_points(img, u[keep] * scale, v[keep] * scale, r[keep], a.max_range, a.dot)
        lensmod.label(img, [f"lens {a.lens}  t {tv:6.2f} s  lag {lag:+.2f} s  LiDAR rev {i} ({dt * 1000:+.0f} ms)  {n} pts",
                            f"colour = range 0 (blue) to {a.max_range:.0f} m (red)"])
        return img

    if a.at:
        for t in parse_list(a.at):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, fr = cap.read()
            if not ok:
                print(f"no frame at {t} s")
                continue
            out = Path(a.out or f"lens{a.lens}_t{t:.1f}.jpg")
            if len(parse_list(a.at)) > 1 or out.suffix.lower() not in (".jpg", ".png"):
                out = out.with_name(f"{out.stem}_t{t:.1f}.jpg")
            cv2.imwrite(str(out), render(fr, t), [cv2.IMWRITE_JPEG_QUALITY, 92])
            print("wrote", out)
        return
    f0 = int(round(a.start * fps))
    f1 = nf if a.duration is None else min(nf, f0 + int(round(a.duration * fps)))
    out = a.out or f"lens{a.lens}_lidar.mp4"
    vo = VideoOut(out, W, H, fps / a.step)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    tic = time.time()
    for f in range(f0, f1):
        ok, fr = cap.read()
        if not ok:
            break
        if (f - f0) % a.step:
            continue
        vo.write(render(fr, f / fps))
        if (f - f0) % 300 == 0:
            print(f"  frame {f - f0}/{f1 - f0}  {time.time() - tic:.0f} s", flush=True)
    vo.close()
    print("wrote", out)


# ------------------------------------------------------------------ stitched
def load_lenses(a):
    yaw = parse_list(a.yaw_fix, float, 6)
    return [st.apply_yaw(lensmod.load_lens(n, a.calib_dir, a.variant), yaw[n - 1]) for n in range(1, 7)]


def cmd_stitched(a):
    paths = [Path(p) for p in parse_list(a.videos, str, 6)] if a.videos else st.find_lens_videos(a.run_dir)
    offsets = parse_list(a.offsets, int, 6)
    W, H = a.width, a.width // 2
    O = st.body_centre(a.calib_dir)
    lenses = load_lenses(a)
    for L in lenses:
        print(f"[stitch] lens {L['n']}: {Path(L['extrinsic']).name}")
    vid = st.LensVideos(paths, offsets)
    n_total = min(nf - off for nf, off in zip(vid.nf, offsets))
    f0 = int(round(a.start * vid.fps))
    f1 = n_total if a.duration is None else min(n_total, f0 + int(round(a.duration * vid.fps)))
    out = Path(a.out or ("stitched_lidar.mp4" if not a.at else "stitched.jpg"))

    if a.workers > 1 and not a.at and f1 - f0 > 60:          # split into chunks, run in parallel, join
        if not shutil.which("ffmpeg"):
            raise SystemExit("--workers > 1 needs ffmpeg on PATH to join the parts")
        bounds = np.linspace(f0, f1, a.workers + 1).astype(int)
        parts, procs = [], []
        tmp = out.with_name(out.stem + "_parts")
        tmp.mkdir(exist_ok=True)
        base = [sys.executable, "-m", "mummas_lidar_camera.project"] + [x for x in sys.argv[1:]]
        base = strip_args(base, ["--workers", "--start", "--duration", "--out"])
        for k in range(a.workers):
            p = tmp / f"part{k}.mp4"
            parts.append(p)
            cmd = base + ["--workers", "1", "--start", f"{bounds[k] / vid.fps:.6f}",
                          "--duration", f"{(bounds[k + 1] - bounds[k]) / vid.fps:.6f}", "--out", str(p), "--no-extrinsic"]
            log = open(tmp / f"part{k}.log", "w")
            procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
        print(f"[stitch] {a.workers} workers on frames {f0}-{f1}; logs in {tmp}")
        bad = [k for k, (p, log) in enumerate(procs) if p.wait() != 0]
        for _, log in procs:
            log.close()
        if bad:
            raise SystemExit(f"workers {bad} failed: see {tmp}")
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        str(out)], check=True)
        csvs = [p.with_suffix(".pairing.csv") for p in parts if p.with_suffix(".pairing.csv").exists()]
        if csvs:
            rows = [c.read_text().splitlines() for c in csvs]
            out.with_suffix(".pairing.csv").write_text("\n".join(rows[0][:1] + sum((r[1:] for r in rows), [])) + "\n")
        write_pano_extrinsic(out, W, H, O, lenses, a, offsets)
        if not a.keep_parts:
            shutil.rmtree(tmp, ignore_errors=True)
        print("wrote", out)
        return

    masks = st.image_circle_masks(paths)
    S = st.Stitcher(lenses, O, W, H, a.radius, a.tau, valid_masks=masks)
    revs = blind = None
    if not a.no_lidar:
        revs = lidar.load(a.pcap, expect=a.lidar_ip)
        if a.mark_blind:
            blind, _ = st.blind_zone_mask(revs, W, H, O)

    def render(frames, tv):
        pano = S.stitch(frames)
        if revs is None:
            return pano, None
        lag = lag_at(tv, a.lag, a.lag_rate)
        i, dt = lidar.pick_rev(revs, tv + lag)
        st.shade(pano, blind)
        u, v, r = st.lidar_to_pano(revs[i]["P"], W, H, O)
        keep = (r > a.min_range) & (r < 150)
        n = lensmod.draw_points(pano, u[keep], v[keep], r[keep], a.max_range, a.dot, wrap=True)
        lines = [f"t {tv:6.2f} s   lag {lag:+.2f} s   LiDAR 1 rev {i} ({dt * 1000:+.0f} ms)   "
                 f"colour = range 0 (blue) to {a.max_range:.0f} m (red)"]
        if blind is not None:
            lines.append("grey hatched = LiDAR 1 blind (view blocked by the vehicle's own mast / LiDAR 2 / frame)")
        lensmod.label(pano, lines)
        return pano, (i, dt, lag, n)

    if a.at:
        for t in parse_list(a.at):
            fr = vid.at(t)
            if fr is None:
                print(f"no frames at {t} s")
                continue
            img, _ = render(fr, t)
            o = out if len(parse_list(a.at)) == 1 and out.suffix.lower() in (".jpg", ".png") else \
                out.with_name(f"{out.stem}_t{t:.1f}.jpg")
            cv2.imwrite(str(o), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print("wrote", o)
        write_pano_extrinsic(out, W, H, O, lenses, a, offsets)
        return

    vo = VideoOut(out, W, H, vid.fps)
    vid.seek(f0)
    pairing = []
    tic = time.time()
    for f in range(f0, f1):
        fr = vid.read()
        if fr is None:
            print(f"  stopped at frame {f}: a lens video ended or could not be decoded")
            break
        img, info = render(fr, f / vid.fps)
        if info:
            pairing.append((f, f / vid.fps, info[2], info[0], info[1], info[3]))
        vo.write(img)
        if (f - f0) % 100 == 0:
            print(f"  frame {f - f0}/{f1 - f0}  {time.time() - tic:.0f} s", flush=True)
    vo.close()
    if pairing:
        out.with_suffix(".pairing.csv").write_text(
            "frame,video_time_s,lag_s,lidar_rev,rev_minus_target_s,points\n" +
            "".join(f"{p[0]},{p[1]:.4f},{p[2]:.4f},{p[3]},{p[4]:.4f},{p[5]}\n" for p in pairing))
    if not a.no_extrinsic:
        write_pano_extrinsic(out, W, H, O, lenses, a, offsets)
    print("wrote", out, f"({time.time() - tic:.0f} s)")


def strip_args(argv, names):
    out, skip = [], False
    for x in argv:
        if skip:
            skip = False
            continue
        if x in names:
            skip = True
            continue
        if any(x.startswith(n + "=") for n in names):
            continue
        out.append(x)
    return out


def write_pano_extrinsic(out, W, H, O, lenses, a, offsets):
    p = Path(out).with_name("extrinsic_L1_stitched_equirect.json")
    E = st.extrinsic_dict(W, H, O, lenses, a.radius, a.tau, offsets,
                          note=f"variant {a.variant}, extra yaw {a.yaw_fix}")
    p.write_text(json.dumps(E, indent=2))
    print("wrote", p)


# ------------------------------------------------------------------ lag
def cmd_lag(a):
    paths = st.find_lens_videos(a.run_dir) if a.run_dir else None
    revs = lidar.load(a.pcap, expect=a.lidar_ip)
    lags = np.round(np.arange(a.lag_min, a.lag_max + 1e-9, a.lag_step), 3)
    lens_ids = parse_list(a.lenses, int)
    caps = {}
    for n in lens_ids:
        p = Path(a.video) if a.video else paths[n - 1]
        caps[n] = cv2.VideoCapture(str(p))
    fps = caps[lens_ids[0]].get(cv2.CAP_PROP_FPS)
    dur = min(c.get(cv2.CAP_PROP_FRAME_COUNT) for c in caps.values()) / fps
    times = np.arange(a.t_start, min(dur - 0.5, revs[-1]["t_mid"] - max(lags) - 0.2), a.t_step)
    grand = np.zeros(len(lags))
    print(f"lags {lags[0]:+.2f} to {lags[-1]:+.2f} s, {len(times)} video times from {times[0]:.1f} to {times[-1]:.1f} s")
    for n in lens_ids:
        L = lensmod.load_lens(n, a.calib_dir, a.variant)
        tot, used = np.zeros(len(lags)), 0
        for t in times:
            caps[n].set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, fr = caps[n].read()
            if not ok:
                continue
            g = cv2.GaussianBlur(cv2.cvtColor(lensmod.upright(fr), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 3)
            gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
            prof = np.full(len(lags), np.nan)
            for k, lag in enumerate(lags):
                i, dt = lidar.pick_rev(revs, t + lag)
                if abs(dt) > 0.06:
                    continue
                P = revs[i]["P"].astype(float)
                sel = lidar.silhouettes(P, 0.8, 4, 3.0, 30.0)
                u, v, r, _ = lensmod.project(L, P[sel], 50.0)
                if len(u) >= 15:
                    prof[k] = gx[v.astype(int), u.astype(int)].mean()
            if np.isnan(prof).mean() > 0.3:
                continue
            tot += np.nan_to_num(prof / np.nanmean(prof), nan=1.0)
            used += 1
        if used == 0:
            print(f"lens {n}: no usable frames")
            continue
        prof = tot / used
        grand += prof
        print(f"lens {n}: {used} frames, best lag {lags[np.argmax(prof)]:+.2f} s, contrast {prof.max() / prof.mean():.3f}")
    if grand.any():
        b = lags[np.argmax(grand)]
        c = grand.max() / grand.mean()
        print(f"\nall lenses: best lag {b:+.2f} s (contrast {c:.3f}; LiDAR revolutions are 0.1 s apart).")
        print("contrast near 1.0 = no clear answer (vehicle standing still, or wrong run). Check with a still:\n"
              f"  mummas-project lens --video ... --pcap ... --lens 1 --lag {b:.2f} --at 10")


# ------------------------------------------------------------------ sync
def _motion_series(path):
    cap = cv2.VideoCapture(str(path))
    prev, win, SY = None, None, []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(fr, (960, 720), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = lensmod.upright(g)[200:520, 160:560].astype(np.float32)
        if win is None:
            win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        SY.append(cv2.phaseCorrelate(prev, g, win)[0][1] if prev is not None else np.nan)
        prev = g
    return np.array(SY)


def cmd_sync(a):
    """Frame offsets from camera shake: all six lenses sit on one rigid body, so the frame-to-frame image shift
    (vertical) has the same time pattern in every lens (opposite sign for the rear lenses)."""
    from concurrent.futures import ProcessPoolExecutor
    paths = st.find_lens_videos(a.run_dir)
    with ProcessPoolExecutor(6) as ex:
        S = list(ex.map(_motion_series, paths))

    def z(x):
        x = np.nan_to_num(x.astype(float))
        x = x - np.convolve(x, np.ones(31) / 31, "same")
        return (x - x.mean()) / (x.std() + 1e-9)

    SR = a.search
    ref = z(S[0])
    offs = []
    print(f"frames read per lens: {[len(s) for s in S]}")
    for n in range(2, 7):
        x = z(S[n - 1])
        L = min(len(ref), len(x)) - 2 * SR
        sc = np.array([np.mean(ref[SR:SR + L] * x[SR + d:SR + d + L]) for d in range(-SR, SR + 1)])
        k = int(np.argmax(np.abs(sc)))
        second = np.max(np.abs(np.r_[sc[:max(0, k - 2)], sc[k + 3:]]))
        offs.append(k - SR)
        print(f"lens {n}: offset {k - SR:+d} frames (|corr| {abs(sc[k]):.2f}, next best {second:.2f}"
              f"{', opposite sign (lens faces away from lens 1)' if sc[k] < 0 else ''})")
    print(f"\n--offsets 0,{','.join(str(o) for o in offs)}")
    print("A peak well above the next best is reliable; side lenses (2, 5) see pitch weakly and can be noisy.")


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="mummas-project", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--calib-dir", default=None, help="folder with lens1..lens6 (default: the repo's calibration/)")
        p.add_argument("--variant", default="yawfix", choices=lensmod.VARIANTS,
                       help="which extrinsic files to use (default yawfix; falls back per lens)")
        p.add_argument("--pcap", default=None, help="LiDAR 1 pcap of the same run")
        p.add_argument("--lidar-ip", default="192.168.11.201", help="expected source IP (LiDAR 1)")
        p.add_argument("--max-range", type=float, default=40.0)
        p.add_argument("--min-range", type=float, default=1.0, help="drop points nearer than this (vehicle body)")
        p.add_argument("--dot", type=int, default=1, help="dot radius in pixels")

    p = sub.add_parser("lens", help="LiDAR on one lens's raw fisheye video")
    common(p)
    p.add_argument("--video", required=True)
    p.add_argument("--lens", type=int, required=True, choices=range(1, 7))
    p.add_argument("--extrinsic", default=None, help="explicit extrinsic JSON (overrides --variant)")
    p.add_argument("--omni", default=None, help="explicit lens file (scaled omni JSON)")
    p.add_argument("--lag", type=float, required=True)
    p.add_argument("--lag-rate", type=float, default=0.0)
    p.add_argument("--max-theta", type=float, default=95.0, help="only points within this angle of the lens axis")
    p.add_argument("--at", default=None, help="video time(s) in s for still pictures, e.g. 5,10,20")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--step", type=int, default=1, help="use every Nth frame")
    p.add_argument("--out-height", type=int, default=1920, help="output height (portrait); 3840 = full size")
    p.add_argument("--out", default=None)

    p = sub.add_parser("stitched", help="stitch the six lenses to 360 and draw LiDAR on it")
    common(p)
    p.add_argument("--run-dir", default=None, help="run folder (LENSn/video_lensn.mp4 or lensn.mp4)")
    p.add_argument("--videos", default=None, help="six comma-separated video paths, lens 1..6 (instead of --run-dir)")
    p.add_argument("--lag", type=float, default=0.0)
    p.add_argument("--lag-rate", type=float, default=0.0)
    p.add_argument("--offsets", default="0,0,0,0,0,0", help="frame offsets of lenses 1..6 (from `sync`)")
    p.add_argument("--yaw-fix", default="0,0,0,0,0,0", help="extra yaw per lens in deg (+ = content moves right)")
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--radius", type=float, default=10.0, help="stitching sphere radius, m")
    p.add_argument("--tau", type=float, default=1.5, help="seam blending width, deg")
    p.add_argument("--mark-blind", action="store_true", help="hatch the directions LiDAR 1 cannot see")
    p.add_argument("--no-lidar", action="store_true", help="stitch only")
    p.add_argument("--at", default=None)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--workers", type=int, default=1, help="parallel processes (each loads its own maps and LiDAR data)")
    p.add_argument("--keep-parts", action="store_true")
    p.add_argument("--no-extrinsic", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--out", default=None)

    p = sub.add_parser("lag", help="measure the LiDAR-camera lag of a run")
    common(p)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--video", default=None, help="single lens video (with --lenses N) instead of --run-dir")
    p.add_argument("--lenses", default="1,2,3,4,5,6")
    p.add_argument("--lag-min", type=float, default=-1.0)
    p.add_argument("--lag-max", type=float, default=6.0)
    p.add_argument("--lag-step", type=float, default=0.05)
    p.add_argument("--t-start", type=float, default=2.0)
    p.add_argument("--t-step", type=float, default=1.0)

    p = sub.add_parser("sync", help="measure frame offsets between the six lens videos")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--search", type=int, default=20)

    a = ap.parse_args(argv)
    if a.cmd == "stitched" and not (a.run_dir or a.videos):
        ap.error("stitched needs --run-dir or --videos")
    if a.cmd == "stitched" and not a.no_lidar and not a.pcap:
        ap.error("stitched needs --pcap (or --no-lidar)")
    if a.cmd in ("lens", "lag") and not a.pcap:
        ap.error(f"{a.cmd} needs --pcap")
    if a.cmd == "lag" and not (a.run_dir or a.video):
        ap.error("lag needs --run-dir or --video")
    {"lens": cmd_lens, "stitched": cmd_stitched, "lag": cmd_lag, "sync": cmd_sync}[a.cmd](a)


if __name__ == "__main__":
    main()
