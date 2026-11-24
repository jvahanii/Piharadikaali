"""
burn_subs.py - burn the subtitles of an .srt file into a video.

  python burn_subs.py <video.mp4> <subtitles.srt> <output.mp4>

Edit the .srt in any text editor (or Subtitle Edit) and run this again to remake the output.
The text is drawn with Pillow and laid over the video with ffmpeg's overlay filter: ffmpeg's own
text filters (drawtext, subtitles) crash on this PC because of fontconfig. The sound is copied as is.
"""
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arial.ttf"]


def parse_srt(path):
    """[(start s, end s, text)] from an .srt file."""
    t = r"(\d+):(\d+):(\d+)[,.](\d+)"
    sec = lambda h, m, s, ms: int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000
    cues = []
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8-sig").replace("\r", "")):
        lines = block.strip().splitlines()
        for i, line in enumerate(lines):
            m = re.match(t + r"\s*-->\s*" + t, line)
            if m:
                text = "\n".join(lines[i + 1:]).strip()
                if text:
                    cues.append((sec(*m.groups()[:4]), sec(*m.groups()[4:]), text))
                break
    return cues


def video_size(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout
    w, h = out.strip().splitlines()[0].split(",")
    return int(w), int(h)


def render_cue(text, w, h, out):
    """Transparent full-frame PNG: white text with a black outline near the bottom, centred."""
    size = round(min(w, h) * 0.055)  # by the shorter side, so portrait phone videos aren't covered in text
    font = next((ImageFont.truetype(f, size) for f in FONTS if Path(f).exists()), None) or ImageFont.load_default()
    chars = max(20, int(w * 0.85 / (size * 0.52)))
    lines = [l for part in text.splitlines() for l in (textwrap.wrap(part, chars) or [""])]
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    stroke, gap = max(2, size // 12), round(size * 0.25)
    heights = [d.textbbox((0, 0), l or " ", font=font, stroke_width=stroke)[3] for l in lines]
    y = h - round(h * 0.07) - sum(heights) - gap * (len(lines) - 1)
    for line, lh in zip(lines, heights):
        lw = d.textlength(line, font=font)
        d.text(((w - lw) / 2, y), line, font=font, fill="white", stroke_width=stroke, stroke_fill="black")
        y += lh + gap
    img.save(out)


def main():
    video, srt, output = (Path(a) for a in sys.argv[1:4])
    cues = parse_srt(srt)
    if not cues:
        sys.exit(f"no subtitles found in {srt}")
    w, h = video_size(video)
    with tempfile.TemporaryDirectory() as tmp:
        inputs, chain, last = ["-i", str(video)], [], "0:v"
        for i, (a, b, text) in enumerate(cues, 1):
            png = Path(tmp) / f"cue{i:03d}.png"
            render_cue(text, w, h, png)
            inputs += ["-i", str(png)]
            chain.append(f"[{last}][{i}:v]overlay=0:0:enable='between(t,{a:.3f},{b:.3f})'[v{i}]")
            last = f"v{i}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(chain),
                        "-map", f"[{last}]", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(output)], check=True)
    print(f"{len(cues)} subtitles -> {output}")


if __name__ == "__main__":
    main()
