#!/usr/bin/env python3
"""
pcap_info.py

Tells you which LiDAR a pcap file really contains, from the packets themselves.

What it actually does
    Reads a classic .pcap and, for the VLP-16 data packets (1206 bytes), counts the
    source IP addresses and destination ports, the number of packets, the duration
    and the packet rate. A VLP-16 sends from its own IP address, so the source IP
    says which sensor produced the file, whatever the file is called. From your
    handover: LiDAR 1 = 192.168.11.201, LiDAR 2 = 192.168.12.201.

How it helps the target
    The LiDAR 1 to camera extrinsic only applies to LiDAR 1's data. The handover also
    notes that the lidar2 paths in metadata.json point to LiDAR 1, so file names and
    metadata cannot be trusted. This checks the file before you build any test on it.

What to expect from a healthy LiDAR 1 clip
    about 754 packets per second, one source IP, port 2368.

Usage
    python pcap_info.py "F:\\...\\lidar_1_clip.pcap" "F:\\...\\lidar_2_clip.pcap"

Nothing here has been run on your data.
"""

import struct
import sys
from collections import Counter

KNOWN = {"192.168.11.201": "LiDAR 1", "192.168.12.201": "LiDAR 2"}


def scan(path):
    ips, ports, other = Counter(), Counter(), 0
    n = 0
    first = last = None
    with open(path, "rb") as f:
        gh = f.read(24)
        magic = gh[:4]
        if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
            e = "<"
        elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
            e = ">"
        else:
            return None, "not a classic .pcap (pcapng?)"
        nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        link = struct.unpack(e + "I", gh[20:24])[0]
        l2 = {1: 14, 113: 16}.get(link)
        if l2 is None:
            return None, f"unsupported link type {link}"
        while True:
            hdr = f.read(16)
            if len(hdr) < 16:
                break
            sec, frac, incl, _ = struct.unpack(e + "IIII", hdr)
            d = f.read(incl)
            off = l2
            if link == 1 and d[12:14] == b"\x81\x00":
                off += 4
            if len(d) < off + 28 or d[off] >> 4 != 4 or d[off + 9] != 17:
                other += 1
                continue
            ihl = (d[off] & 0x0F) * 4
            payload_len = len(d) - (off + ihl + 8)
            if payload_len != 1206:
                other += 1
                continue
            t = sec + frac * (1e-9 if nano else 1e-6)
            first = t if first is None else first
            last = t
            n += 1
            ips[".".join(str(x) for x in d[off + 12:off + 16])] += 1
            ports[struct.unpack(">H", d[off + ihl + 2:off + ihl + 4])[0]] += 1
    return dict(n=n, ips=ips, ports=ports, other=other, dur=(last - first) if n > 1 else 0.0), None


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        print(f"\n{p}")
        info, err = scan(p)
        if err:
            print(f"  {err}")
            continue
        if info["n"] == 0:
            print(f"  no 1206-byte data packets ({info['other']} other packets): empty, or not a VLP-16 data capture")
            continue
        rate = info["n"] / info["dur"] if info["dur"] > 0 else float("nan")
        print(f"  {info['n']} data packets over {info['dur']:.1f} s = {rate:.0f} packets/s "
              f"(a healthy VLP-16 gives about 754); {info['other']} other packets")
        for ip, c in info["ips"].most_common():
            print(f"  source IP {ip}: {c} packets  -> {KNOWN.get(ip, 'not one of the two known sensor addresses')}")
        print(f"  destination port(s): {dict(info['ports'])}")
        if len(info["ips"]) > 1:
            print("  more than one source in this file")


if __name__ == "__main__":
    main()
