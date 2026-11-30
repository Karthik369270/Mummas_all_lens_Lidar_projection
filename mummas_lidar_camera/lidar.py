"""VLP-16 pcap reading and decoding (same decoder as the project's project_video.py).

Points are in the decoded LiDAR frame: x forward, y left, z up. For lens 1 this frame was confirmed to be
the extrinsics' frame (frame yaw 0). Each revolution is a dict with P (N x 3, m), t (per-point time, s from the
first data packet) and t_mid.
"""
from __future__ import annotations

import struct
from collections import Counter
from pathlib import Path

import numpy as np

VERT_DEG = np.array([-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15], float)
VERT = np.radians(VERT_DEG)
BLOCK_S = 55.296e-6      # one firing cycle (both sequences)
SEQ_S = 18.432e-6        # one sequence of 16 lasers
CH_S = 2.304e-6          # between lasers in a sequence
KNOWN_IPS = {"192.168.11.201": "LiDAR 1", "192.168.12.201": "LiDAR 2"}


def _udp(frame, linktype):
    off = {1: 14, 113: 16, 0: 4, 101: 0, 12: 0}.get(linktype, 14)
    if linktype == 1 and len(frame) > 14 and frame[12:14] == b"\x81\x00":
        off = 18
    if len(frame) < off + 28:
        return None
    ip = frame[off:]
    if ip[0] >> 4 != 4 or ip[9] != 17:
        return None
    ihl = (ip[0] & 15) * 4
    udp = ip[ihl:]
    if len(udp) < 8:
        return None
    src = ".".join(str(b) for b in ip[12:16])
    dport = struct.unpack(">H", udp[2:4])[0]
    return src, dport, udp[8:]


def read_packets(path, port=2368, want_ip=None):
    """(timestamp_s, 1206-byte payload) of the VLP-16 data packets, and a Counter of source IPs.
    Classic pcap and pcapng are both read."""
    data = Path(path).read_bytes()
    magic = data[:4]
    out, ips = [], Counter()

    def take(ts, r):
        if r and r[1] == port and len(r[2]) == 1206:
            ips[r[0]] += 1
            if want_ip is None or r[0] == want_ip:
                out.append((ts, r[2]))

    if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
        le = magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1")
        nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        e = "<" if le else ">"
        linktype = struct.unpack(e + "I", data[20:24])[0] & 0xFFFF
        pos, div = 24, (1e9 if nano else 1e6)
        while pos + 16 <= len(data):
            sec, frac, incl, _ = struct.unpack(e + "IIII", data[pos:pos + 16])
            pos += 16
            take(sec + frac / div, _udp(data[pos:pos + incl], linktype))
            pos += incl
    elif magic == b"\x0a\x0d\x0d\x0a":
        pos, linktype, res = 0, 1, 1e-6
        while pos + 12 <= len(data):
            btype, blen = struct.unpack("<II", data[pos:pos + 8])
            body = data[pos + 8:pos + blen - 4]
            if btype == 1:
                linktype = struct.unpack("<H", body[:2])[0]
                o = 8
                while o + 4 <= len(body):
                    code, ln = struct.unpack("<HH", body[o:o + 4])
                    if code == 0:
                        break
                    if code == 9:
                        v = body[o + 4]
                        res = 10.0 ** (-(v & 0x7F)) if not v & 0x80 else 2.0 ** (-(v & 0x7F))
                    o += 4 + ((ln + 3) // 4) * 4
            elif btype == 6:
                _, th, tl, cap, _ = struct.unpack("<IIIII", body[:20])
                take(((th << 32) | tl) * res, _udp(body[20:20 + cap], linktype))
            if blen <= 0:
                break
            pos += blen
    else:
        raise SystemExit(f"{path}: not a pcap or pcapng file")
    if not out:
        raise SystemExit(f"no 1206-byte UDP packets on port {port} in {path}")
    return out, ips


def decode(packets, t0=None):
    """List of revolutions with native-frame points (x forward, y left, z up)."""
    t0 = packets[0][0] if t0 is None else t0
    ts = np.array([p[0] for p in packets]) - t0
    raw = np.frombuffer(b"".join(p[1] for p in packets), np.uint8).reshape(len(packets), 1206)
    n = len(raw)
    blk = raw[:, :1200].reshape(n, 12, 100).astype(np.uint32)
    az = (blk[:, :, 2] | (blk[:, :, 3] << 8)) / 100.0
    d = blk[:, :, 4:].reshape(n, 12, 32, 3)
    dist = (d[..., 0] | (d[..., 1] << 8)).reshape(n, 12, 2, 16) * 0.002
    gap = np.zeros_like(az)
    gap[:, :11] = (az[:, 1:] - az[:, :-1]) % 360.0
    gap[:, 11] = gap[:, 10]
    azf = np.empty((n, 12, 2, 16))
    azf[:, :, 0, :] = az[..., None]
    azf[:, :, 1, :] = (az + gap / 2.0)[..., None]
    azf %= 360.0
    om = VERT[None, None, None, :]
    a = np.radians(azf)
    x = dist * np.cos(om) * np.sin(a)
    y = dist * np.cos(om) * np.cos(a)
    z = dist * np.sin(om) + 0 * a
    blk_start = ts[:, None] - (12 - np.arange(12))[None, :] * BLOCK_S
    tpt = (blk_start[:, :, None, None] + np.arange(2)[None, None, :, None] * SEQ_S
           + np.arange(16)[None, None, None, :] * CH_S) + 0 * a
    flat = az.reshape(-1)
    wrap = np.diff(flat) < -180.0
    rev_blk = np.concatenate([[0], np.cumsum(wrap)])
    rev = np.broadcast_to(rev_blk.reshape(n, 12)[:, :, None, None], dist.shape)
    ok = dist > 0.4
    P = np.stack([x[ok], y[ok], z[ok]], axis=1).astype(np.float32)
    T = tpt[ok]
    RV = rev[ok]
    cuts = np.flatnonzero(np.diff(RV)) + 1
    revs = []
    for s, e in zip(np.r_[0, cuts], np.r_[cuts, len(RV)]):
        revs.append(dict(P=P[s:e], t=T[s:e], t_mid=float(T[s:e].mean())))
    if len(revs) > 2:
        med = np.median([len(r["P"]) for r in revs])
        revs = [r for r in revs if len(r["P"]) >= 0.8 * med]
    return revs


def load(path, port=2368, expect="192.168.11.201"):
    """Read and decode a pcap; refuses a file whose packets come from another sensor than `expect`."""
    pk, ips = read_packets(path, port)
    src = ips.most_common(1)[0][0]
    who = KNOWN_IPS.get(src, "unknown sensor")
    print(f"[lidar] {Path(path).name}: {len(pk)} packets, source {src} ({who})")
    if expect and src != expect:
        raise SystemExit(f"[lidar] expected packets from {expect} ({KNOWN_IPS.get(expect)}); this file is {src} ({who}). "
                         "The extrinsics are for LiDAR 1 only. Pass --lidar-ip to override.")
    revs = decode(pk)
    print(f"[lidar] {len(revs)} revolutions over {revs[-1]['t_mid'] - revs[0]['t_mid']:.1f} s")
    return revs


def pick_rev(revs, target):
    mids = np.array([r["t_mid"] for r in revs])
    i = int(np.argmin(np.abs(mids - target)))
    return i, float(mids[i] - target)


def silhouettes(P, jump=0.8, min_rings=4, rmin=6.0, rmax=40.0):
    """Indices of near-side points of vertical range jumps that continue over >= min_rings rings
    (poles, wall ends, vehicle sides). Same rule as edge_align_video.py."""
    r = np.linalg.norm(P, axis=1)
    el = np.degrees(np.arctan2(P[:, 2], np.hypot(P[:, 0], P[:, 1])))
    ring = np.argmin(np.abs(el[:, None] - np.sort(VERT_DEG)[None, :]), axis=1)
    az = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    cand = []
    for k in range(16):
        idx = np.flatnonzero(ring == k)
        if len(idx) < 50:
            continue
        idx = idx[np.argsort(az[idx])]
        d = np.diff(r[idx])
        for j in np.flatnonzero(np.abs(d) > jump):
            near = idx[j] if d[j] > 0 else idx[j + 1]
            if rmin <= r[near] <= rmax:
                cand.append((az[near], k, 1 if d[j] > 0 else -1, near))
    if not cand:
        return np.zeros(0, int)
    C = np.array(cand)
    keep = []
    for s in (1, -1):
        Cs = C[C[:, 2] == s]
        Cs = Cs[np.argsort(Cs[:, 0])]
        for i in range(len(Cs)):
            m = np.abs(Cs[:, 0] - Cs[i, 0]) < 0.5
            if len(np.unique(Cs[m, 1])) >= min_rings:
                keep.append(int(Cs[i, 3]))
    return np.unique(np.array(keep, int))
