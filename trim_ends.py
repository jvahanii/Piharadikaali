"""
trim_ends.py - trim rendered clips the way the user trims by hand: the ride-away tail, and the
standing-still start of drops.

  python trim_ends.py <folder with .360> <review folder> <rendered clip folder> [--dry-run]

Rule (fitted to the user's LosslessCut trims of 46/part 2, see end_rule.json): end the clip once the
rider's tracked height drops below `frac` of their size at the trick (and below `floor` px in the
scan), but never sooner than `after_peak` s after the speed peak and never later than the judged end.
Long clips (grinds/slides longer than 7 s) and falls keep their judged end, since the rider can shrink
mid-trick there. Trimming copies the stream (no re-encode), so the clips can still be joined with -c copy.

Start rule (start_rule.json, fitted to the user's notes on week 48): a drop that starts from standing still
(off a ledge, or a drop-in from the coping) starts `keep` s before the rider's feet start to move, which
is about 1 s before the crouch you can see. "Moving" is a feet speed of at least `thr` body heights per
second for `run` s in a row. When the rider is already moving at the clip start (rolling in, an ollie up
onto the ledge, a grind), the start is kept. A start trim re-encodes the clip and renames it to its new
start time; a second run finds the renamed clip and leaves its start alone.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tricks as tk  # noqa: E402

RULE = json.load(open(Path(__file__).resolve().parent / "end_rule.json"))
START = json.load(open(Path(__file__).resolve().parent / "start_rule.json"))


def feet_speed(s, times, yaw, pitch, h):
    """Speed of the rider's feet (bottom of the box) in body heights per second, per scan frame.
    The feet stay put while the arms swing, so this tells standing from riding better than the box centre."""
    ys, ps = np.radians(yaw), np.radians(pitch - h / 2)
    vec = np.stack([np.cos(ps) * np.sin(ys), np.sin(ps), np.cos(ps) * np.cos(ys)], 1)
    sp = np.zeros(len(times))
    sp[1:] = np.linalg.norm(vec[1:] - vec[:-1], axis=1) * s["fps"] / np.maximum(np.radians(h[1:]), np.radians(2))
    return sp


def still_start(start, end, times, sp, fps):
    """New start for a clip that opens with the rider standing still, or None to keep the start."""
    sel = (times >= start - 1e-6) & (times <= end)
    t, x = times[sel], sp[sel]
    if len(x) < 5:
        return None
    med = np.array([np.median(x[max(0, i - 2):i + 3]) for i in range(len(x))])  # drops single-frame jumps
    moving = med >= START["thr"]
    k = max(1, round(START["run"] * fps))
    run = np.convolve(moving.astype(int), np.ones(k, int), "valid") >= k
    if not run.any():
        return None
    i = int(np.argmax(run))
    if i == 0 or moving[:i].mean() > START["max_moving"]:
        return None  # moving from the start: rolling in, an ollie up onto the ledge, a grind
    new = float(t[i]) - START["keep"]
    return new if new - start >= START["min_cut"] else None


def rule_end(start, end, peak, times, h):
    g = np.arange(max(start, peak - 1), end, 0.1)
    hh = np.convolve(np.interp(g, times, h), np.ones(3) / 3, "same")
    i0 = int(np.argmax(hh))
    thr = max(RULE["frac"] * hh[i0], RULE["floor"])
    lo = max(i0, int(round((peak + RULE["after_peak"] - g[0]) / 0.1)))
    below = np.where(hh[lo:] < thr)[0]
    e = g[lo + below[0]] + RULE["pad"] if len(below) else end
    return float(min(max(e, peak + RULE["after_peak"]), end))


def main():
    folder, review, clips = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    dry = "--dry-run" in sys.argv
    cands = {c["n"]: c for c in json.load(open(review / "candidates.json"))}
    jobs = sorted(json.load(open(review / "jobs.json")), key=lambda j: (cands[j["n"]]["clip"], cands[j["n"]]["t"]))
    prev_end, scans, saved = {}, {}, 0.0
    for j in jobs:
        c = cands[j["n"]]
        stem = Path(c["clip"]).stem
        start = max(0.0, j["start"], prev_end.get(c["clip"], 0.0))
        end = j["end"]
        prev_end[c["clip"]] = end
        f = clips / f"{stem}_{start:05.1f}s_{j['label']}.mp4"
        trimmed_before = False
        if not f.exists():
            # a clip whose start was trimmed on an earlier run carries its new start in its name
            later = [g for g in clips.glob(f"{stem}_*s_{j['label']}.mp4")
                     if start < float(g.name[len(stem) + 1:].split("s_")[0]) < end]
            if not later:
                print(f"missing {f.name}")
                continue
            f, trimmed_before = later[0], True
            start = float(f.name[len(stem) + 1:].split("s_")[0])
        if stem not in scans:
            scans[stem] = tk.load_scan(folder / ".autoreframe" / f"{stem}.scan.npz")
        s = scans[stem]
        times, (yaw, pitch, h) = tk.follow_path(s, c["det"], start - 1, end + 1)
        new_start = None if trimmed_before else still_start(start, end, times, feet_speed(s, times, yaw, pitch, h),
                                                            s["fps"])
        if j["label"] == "fall" or end - start > 7.0:
            new_end, why = end, " (end kept: fall or long trick)"
        else:
            new_end, why = rule_end(new_start or start, end, c["t"], times, h), ""
        cut_start = (new_start - start) if new_start else 0.0
        note = f", start +{cut_start:.1f}s (stood still)" if new_start else ""
        print(f"{f.name:32s} {end - start:4.1f}s -> {new_end - (new_start or start):4.1f}s{note}{why}")
        if dry or (cut_start == 0 and end - new_end < 0.2):
            continue
        if new_start:
            out = clips / f"{stem}_{new_start:05.1f}s_{j['label']}.mp4"
            tmp = out.with_suffix(".tmp.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{cut_start:.3f}", "-i", str(f),
                            "-t", f"{new_end - new_start:.3f}", "-map", "0:v:0", "-map", "0:a:0?",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "192k", str(tmp)], check=True)
            tmp.replace(out)
            if out != f:
                f.unlink()
        else:
            tmp = f.with_suffix(".tmp.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(f), "-t", f"{new_end - start:.3f}", "-c", "copy",
                            "-map", "0", str(tmp)], check=True)
            tmp.replace(f)
        saved += cut_start + (end - new_end)
    print(f"trimmed {saved:.1f} s in total")


if __name__ == "__main__":
    main()
