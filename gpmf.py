"""Minimal reader for the GoPro GPMF metadata track (gpmd) of .360 / .mp4 clips.

    payloads(path)        -> [(pts s, duration s, bytes)] of the metadata track
    series(payloads, key) -> (times s, samples) of one sensor stream, e.g. CORI, GRAV, ACCL, GYRO

python gpmf.py <clip> prints the streams found in one payload.
"""
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

TYPES = {"b": ("b", 1), "B": ("B", 1), "c": ("c", 1), "d": ("d", 8), "f": ("f", 4), "F": ("4s", 4),
         "j": ("q", 8), "J": ("Q", 8), "l": ("i", 4), "L": ("I", 4), "s": ("h", 2), "S": ("H", 2),
         "q": ("i", 4), "Q": ("q", 8), "U": ("c", 1)}


def klv(buf, pos=0, end=None):
    end = len(buf) if end is None else end
    while pos + 8 <= end:
        key = buf[pos:pos + 4].decode("latin1")
        typ = chr(buf[pos + 4])
        size = buf[pos + 5]
        rep = struct.unpack(">H", buf[pos + 6:pos + 8])[0]
        n = size * rep
        data_pos = pos + 8
        yield key, typ, size, rep, data_pos, n
        pos = data_pos + ((n + 3) & ~3)


def payloads(path):
    """[(pts s, duration s, bytes)] of the gpmd track."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=index,codec_tag_string",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    idx = [line.split(",")[0] for line in probe.split() if line.endswith("gpmd")][0]
    pk = subprocess.run(["ffprobe", "-v", "error", "-select_streams", idx, "-show_entries",
                         "packet=pts_time,duration_time,size", "-of", "csv=p=0", str(path)],
                        capture_output=True, text=True).stdout
    rows = [line.split(",") for line in pk.split()]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", f"0:{idx}", "-c", "copy", "-f", "data", "-"],
                         capture_output=True).stdout
    out, pos = [], 0
    for r in rows:
        pts, d, size = float(r[0]), float(r[1]), int(r[2])
        out.append((pts, d, raw[pos:pos + size]))
        pos += size
    return out


def decode(buf, typ, size, rep, p, n):
    if typ == "c" or typ == "U":
        return buf[p:p + n].decode("latin1").rstrip("\x00")
    fmt, w = TYPES[typ]
    per = size // w
    vals = struct.unpack(">" + fmt * (per * rep), buf[p:p + per * rep * w])
    a = np.array(vals, dtype=float)
    if typ == "q":
        a /= 65536.0
    return a.reshape(rep, per) if per > 1 else a


def streams(buf):
    """{stream key: dict of that stream's entries (the samples under the key itself, plus SCAL, STMP, ORIN...)}"""
    res = {}
    for key, typ, size, rep, p, n in klv(buf):
        if key != "DEVC":
            continue
        for k2, t2, s2, r2, p2, n2 in klv(buf, p, p + n):
            if k2 != "STRM":
                continue
            info = {}
            last_data = None
            for k3, t3, s3, r3, p3, n3 in klv(buf, p2, p2 + n2):
                if t3 == "\x00":
                    continue
                if t3 == "?":
                    info[k3] = buf[p3:p3 + n3]
                    last_data = k3
                    continue
                try:
                    info[k3] = decode(buf, t3, s3, r3, p3, n3)
                except Exception as e:
                    info[k3] = f"<{t3} {s3}x{r3}: {e}>"
                last_data = k3
            if last_data:
                res[last_data] = info
    return res


def series(pl, key):
    """(times s, samples / SCAL) of one stream over all payloads; samples spread evenly over each payload."""
    ts, vals = [], []
    for pts, d, buf in pl:
        s = streams(buf).get(key)
        if s is None:
            continue
        a = np.asarray(s[key], float)
        if a.ndim == 1:
            a = a[:, None]
        sc = np.asarray(s.get("SCAL", 1.0), float)
        if sc.size in (1, a.shape[1]):
            a = a / sc.reshape(1, -1)
        n = len(a)
        ts.append(pts + (np.arange(n) + 0.5) / n * d)
        vals.append(a)
    return np.concatenate(ts), np.concatenate(vals)


if __name__ == "__main__":
    pl = payloads(Path(sys.argv[1]))
    print(len(pl), "payloads; first pts", pl[0][0], "dur", pl[0][1])
    for k, info in streams(pl[1][2]).items():
        d = info[k]
        meta = {kk: (vv if not isinstance(vv, np.ndarray) or vv.size < 8 else f"arr{vv.shape}")
                for kk, vv in info.items() if kk != k}
        print(k, getattr(d, "shape", None), meta)
